"""Build v2 LoRA training data (for Qwen3-4B): v1's own pairs + pairs aimed at its four mistake kinds
+ fix-the-error examples + fewer public pairs.

Mistake kinds (from Qwen3-4B on hard_questions.py): it drops the time period ("daily trend"), counts
instead of computing a rate, gets "A but not B" logic wrong, and uses non-DuckDB functions (date_parse)
and repeats them on retry.

- Own pairs: v1 templates + HAND (build_train.py), plus time-period, rate, anti-join and DuckDB-date
  pairs below. Every SQL runs through the app's guarded executor.
- Repair examples: a correct own pair's SQL with one realistic mistake, kept only if DuckDB rejects it,
  written as the app's retry turn: system prompt + remediation_prompt(question, broken SQL, DuckDB's
  real error) -> the correct SQL.
- Public pairs: N_PUBLIC (default 100) sampled from the public pairs already in eval/ft_data (v1).
- Leakage guard: v1's guard, extended to the held-out questions (heldout_questions.py).

    .venv/bin/python -I eval/build_train_v2.py eval/ft_data_v2            # N_PUBLIC=0 for none
"""

from __future__ import annotations

import io
import itertools
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))

import polars as pl  # noqa: E402

import build_train as v1  # noqa: E402
from agent import prompts  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402
from heldout_questions import HELDOUT  # noqa: E402

rng = random.Random(11)
N_PUBLIC = int(os.environ.get("N_PUBLIC", "100"))
N_TIME, N_REPAIR = 60, 150
S, LAKE, WH, CRM, UP = "data/sample", "data/test/lake", "data/test/warehouse.duckdb", "data/test/crm.sqlite", "data/test/upload_me"

# ----------------------------------------------------------------------------- time periods
# (src, FROM ..., date expression, measures [(phrase, expr, alias)], dims [(phrase, expr, alias)], units)
TIME_SPECS = [
    (S, "orders o", "o.order_date",
     [("revenue", "SUM(o.revenue)", "total_revenue"), ("order count", "COUNT(*)", "order_count"),
      ("units sold", "SUM(o.quantity)", "units_sold")],
     [("order status", "o.status", "status")], ["week", "month", "quarter", "year"]),
    (S, "orders o JOIN customers c ON o.customer_id = c.customer_id", "o.order_date",
     [("revenue", "SUM(o.revenue)", "total_revenue"), ("number of distinct customers", "COUNT(DISTINCT o.customer_id)", "customer_count")],
     [("customer segment", "c.segment", "segment")], ["month", "quarter", "year"]),
    (LAKE, "attendance a", "a.work_date",
     [("hours worked", "SUM(a.hours_worked)", "total_hours"), ("shift count", "COUNT(*)", "shift_count"),
      ("average shift length", "AVG(a.hours_worked)", "avg_shift_hours")],
     [], ["day", "week", "month"]),
    (LAKE, "employees e", "e.hire_date",
     [("number of hires", "COUNT(*)", "hires")], [("city", "e.city", "city")], ["quarter", "year"]),
    (WH, "invoices i", "i.issue_date",
     [("invoiced amount", "SUM(i.amount)", "invoiced_amount"), ("invoice count", "COUNT(*)", "invoice_count")],
     [("customer", "i.customer", "customer")], ["week", "month", "year"]),
    (WH, "payments p", "p.paid_date",
     [("amount paid", "SUM(p.amount)", "amount_paid"), ("payment count", "COUNT(*)", "payment_count")],
     [], ["day", "week", "month", "quarter"]),
    (CRM, "deals d", "CAST(d.close_date AS DATE)",
     [("deal amount", "SUM(d.amount)", "deal_amount"), ("deal count", "COUNT(*)", "deal_count")],
     [("owner", "d.owner", "owner"), ("stage", "d.stage", "stage")], ["month", "quarter", "year"]),
    (UP, "support_tickets t", "t.opened_date",
     [("ticket count", "COUNT(*)", "ticket_count"), ("average CSAT score", "AVG(t.csat_score)", "avg_csat")],
     [("priority", "t.priority", "priority")], ["day", "week", "month"]),
    (UP, "web_traffic w", "w.visit_date",
     [("sessions", "SUM(w.sessions)", "total_sessions"), ("average bounce rate", "AVG(w.bounce_rate)", "avg_bounce_rate")],
     [("page", "w.page", "page")], ["day", "week", "month"]),
]
ADJ = {"day": "daily", "week": "weekly", "month": "monthly", "quarter": "quarterly", "year": "yearly"}
TIME_WORDING = [  # (wording, uses_dim)
    ("{Adj} {m}", False),
    ("{M} per {unit}", False),
    ("{M} by {unit}", False),
    ("{Adj} {m} by {d}", True),
    ("{M} per {unit} for each {d}", True),
    ("{Adj} {m} trend by {d}", True),
    ("Show the {adj} trend of {m}", False),
]


def time_period_pairs():
    out = []
    for src, frm, dexpr, measures, dims, units in TIME_SPECS:
        for (mp, mexpr, malias), unit, (wording, uses_dim) in itertools.product(measures, units, TIME_WORDING):
            for dim in (dims if uses_dim else [None]):
                if unit == "day":
                    period, palias = dexpr, "day"
                elif unit == "year":
                    period, palias = f"year({dexpr})", "year"
                else:
                    period, palias = f"date_trunc('{unit}', {dexpr})", f"{unit}_start"
                q = wording.format(Adj=ADJ[unit].capitalize(), adj=ADJ[unit], M=v1.cap(mp), m=mp, unit=unit,
                                   d=dim[0] if dim else "")
                cols = [f"{period} AS {palias}"] + ([f"{dim[1]} AS {dim[2]}"] if dim else []) + [f"{mexpr} AS {malias}"]
                keys = "1, 2" if dim else "1"
                sql = f"SELECT {', '.join(cols)} FROM {frm} GROUP BY {keys} ORDER BY {keys}"
                out.append((src, q, sql))
    rng.shuffle(out)
    return out[:N_TIME]


# ----------------------------------------------------------------------------- rates
# (src, FROM ..., things, condition phrase, condition SQL, denominator filter or None, dims)
RATE_SPECS = [
    (S, "orders o JOIN customers c ON o.customer_id = c.customer_id", "orders", "returned", "o.status = 'returned'", None,
     [("customer segment", "c.segment"), ("customer region", "c.region")]),
    (S, "orders o JOIN products p ON o.product_id = p.product_id", "orders", "cancelled", "o.status = 'cancelled'", None,
     [("product category", "p.category")]),
    (S, "orders o JOIN products p ON o.product_id = p.product_id", "completed orders", "with more than one unit",
     "o.quantity > 1", "o.status = 'completed'", [("product category", "p.category")]),
    (CRM, "deals d JOIN accounts a ON d.account_id = a.account_id", "closed deals", "won", "d.stage = 'Closed Won'",
     "d.stage IN ('Closed Won', 'Closed Lost')", [("account country", "a.country")]),
    (CRM, "deals d", "deals", "worth over 1,000,000", "d.amount > 1000000", None, [("owner", "d.owner"), ("stage", "d.stage")]),
    (UP, "support_tickets t", "tickets", "resolved within 12 hours", "t.resolution_hours <= 12", None, [("channel", "t.channel")]),
    (UP, "support_tickets t", "high-priority tickets", "rated 1 or 2 for CSAT", "t.csat_score <= 2", "t.priority = 'high'",
     [("channel", "t.channel")]),
    (LAKE, "attendance a JOIN employees e ON a.employee_id = e.employee_id", "shifts", "shorter than 7 hours",
     "a.hours_worked < 7", None, [("city", "e.city")]),
    (LAKE, "employees e JOIN departments d ON e.department_id = d.department_id", "employees", "earning over 150,000 a month",
     "e.monthly_salary > 150000", None, [("department", "d.department_name"), ("city", "e.city")]),
    (WH, "invoices i", "invoices", "with payment terms longer than 30 days",
     "date_diff('day', i.issue_date, i.due_date) > 30", None, [("customer", "i.customer")]),
]


def rate_pairs():
    out = []
    for src, frm, things, cond, cond_sql, denom, dims in RATE_SPECS:
        where = f" WHERE {denom}" if denom else ""
        for (dp, dexpr), pct in itertools.product(dims, (True, False)):
            if pct:
                q = f"Percentage of {things} {cond}, by {dp}"
                val = f"100.0 * AVG(CASE WHEN {cond_sql} THEN 1.0 ELSE 0.0 END) AS pct"
            else:
                q = f"Share of {things} {cond} for each {dp}"
                val = f"AVG(CASE WHEN {cond_sql} THEN 1.0 ELSE 0.0 END) AS share"
            out.append((src, q, f"SELECT {dexpr} AS {dp.replace(' ', '_')}, {val} FROM {frm}{where} GROUP BY 1 ORDER BY 2 DESC"))
    return out


# ----------------------------------------------------------------------------- anti-joins, DuckDB dates
HAND2 = [
    # A but not B
    (S, "Customers who ordered in 2025 but never cancelled an order",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND year(o.order_date) = 2025) AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.status = 'cancelled') ORDER BY c.customer_id"),
    (S, "Product categories with no cancelled orders in 2025",
     "SELECT DISTINCT p.category FROM products p WHERE p.category NOT IN (SELECT p2.category FROM orders o JOIN products p2 ON o.product_id = p2.product_id WHERE o.status = 'cancelled' AND year(o.order_date) = 2025) ORDER BY 1"),
    (S, "Customers with a completed order in the first half of 2024 but none in the second half of 2024",
     "SELECT customer_id FROM orders WHERE status = 'completed' AND order_date >= DATE '2024-01-01' AND order_date < DATE '2024-07-01' EXCEPT SELECT customer_id FROM orders WHERE status = 'completed' AND order_date >= DATE '2024-07-01' AND order_date < DATE '2025-01-01' ORDER BY 1"),
    (S, "Enterprise customers who never ordered a product from the Laptops category",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE c.segment = 'Enterprise' AND NOT EXISTS (SELECT 1 FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.customer_id = c.customer_id AND p.category = 'Laptops') ORDER BY c.customer_id"),
    (LAKE, "Employees with no attendance records in March 2026",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE NOT EXISTS (SELECT 1 FROM attendance a WHERE a.employee_id = e.employee_id AND a.work_date >= DATE '2026-03-01' AND a.work_date < DATE '2026-04-01') ORDER BY e.employee_id"),
    (LAKE, "Departments that have no employees based in Bangkok",
     "SELECT d.department_name FROM departments d WHERE NOT EXISTS (SELECT 1 FROM employees e WHERE e.department_id = d.department_id AND e.city = 'Bangkok') ORDER BY 1"),
    (WH, "Customers with no invoices issued in the first quarter of 2026",
     "SELECT DISTINCT i.customer FROM invoices i EXCEPT SELECT customer FROM invoices WHERE issue_date >= DATE '2026-01-01' AND issue_date < DATE '2026-04-01' ORDER BY 1"),
    (WH, "Invoices issued in 2025 that have no payment",
     "SELECT i.invoice_id, i.customer, i.amount FROM invoices i WHERE year(i.issue_date) = 2025 AND NOT EXISTS (SELECT 1 FROM payments p WHERE p.invoice_id = i.invoice_id) ORDER BY i.invoice_id"),
    (WH, "Customers who have never paid an invoice late",
     "SELECT DISTINCT i.customer FROM invoices i WHERE NOT EXISTS (SELECT 1 FROM invoices i2 JOIN payments p ON p.invoice_id = i2.invoice_id WHERE i2.customer = i.customer AND p.paid_date > i2.due_date) ORDER BY 1"),
    (CRM, "Owners with no Closed Lost deals",
     "SELECT DISTINCT d.owner FROM deals d WHERE NOT EXISTS (SELECT 1 FROM deals d2 WHERE d2.owner = d.owner AND d2.stage = 'Closed Lost') ORDER BY 1"),
    (CRM, "Industries with no deals in the Negotiation stage",
     "SELECT DISTINCT a.industry FROM accounts a EXCEPT SELECT a.industry FROM accounts a JOIN deals d ON d.account_id = a.account_id WHERE d.stage = 'Negotiation' ORDER BY 1"),
    (CRM, "Accounts with deals closing in 2025 but none closing in 2026",
     "SELECT a.account_id, a.name FROM accounts a WHERE EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND year(CAST(d.close_date AS DATE)) = 2025) AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND year(CAST(d.close_date AS DATE)) = 2026) ORDER BY a.account_id"),
    (UP, "Pages that never had more than 1000 sessions from google on a single day",
     "SELECT DISTINCT w.page FROM web_traffic w WHERE NOT EXISTS (SELECT 1 FROM web_traffic w2 WHERE w2.page = w.page AND w2.source = 'google' AND w2.sessions > 1000) ORDER BY 1"),
    (UP, "Channels with no urgent ticket resolved within 4 hours",
     "SELECT DISTINCT t.channel FROM support_tickets t WHERE NOT EXISTS (SELECT 1 FROM support_tickets t2 WHERE t2.channel = t.channel AND t2.priority = 'urgent' AND t2.resolution_hours <= 4) ORDER BY 1"),
    # DuckDB dates: string dates need CAST, date_diff / dayofweek / monthname / last_day / INTERVAL
    (CRM, "Deals closing within 90 days after 2026-06-01",
     "SELECT d.deal_id, d.stage, d.amount, CAST(d.close_date AS DATE) AS close_date FROM deals d WHERE CAST(d.close_date AS DATE) BETWEEN DATE '2026-06-01' AND DATE '2026-06-01' + INTERVAL 90 DAY ORDER BY close_date"),
    (CRM, "Average deal amount by close month name",
     "SELECT monthname(CAST(d.close_date AS DATE)) AS close_month, AVG(d.amount) AS avg_amount FROM deals d GROUP BY 1, month(CAST(d.close_date AS DATE)) ORDER BY month(CAST(d.close_date AS DATE))"),
    (CRM, "Number of deals with a close date on a weekend",
     "SELECT COUNT(*) AS weekend_deals FROM deals d WHERE dayofweek(CAST(d.close_date AS DATE)) IN (0, 6)"),
    (CRM, "Earliest and latest close date for each owner",
     "SELECT d.owner, MIN(CAST(d.close_date AS DATE)) AS first_close, MAX(CAST(d.close_date AS DATE)) AS last_close FROM deals d GROUP BY d.owner ORDER BY d.owner"),
    (CRM, "Days from 2026-01-01 until the close date for open Proposal deals",
     "SELECT d.deal_id, date_diff('day', DATE '2026-01-01', CAST(d.close_date AS DATE)) AS days_to_close FROM deals d WHERE d.stage = 'Proposal' ORDER BY days_to_close"),
    (S, "Average days between a customer's signup and their latest order, by segment",
     "WITH last AS (SELECT o.customer_id, MAX(o.order_date) AS last_order FROM orders o GROUP BY 1) SELECT c.segment, AVG(date_diff('day', c.signup_date, l.last_order)) AS avg_days FROM customers c JOIN last l ON l.customer_id = c.customer_id GROUP BY c.segment ORDER BY avg_days DESC"),
    (S, "Number of orders placed within 30 days of the customer's signup, by region",
     "SELECT c.region, COUNT(*) AS early_orders FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE date_diff('day', c.signup_date, o.order_date) BETWEEN 0 AND 30 GROUP BY c.region ORDER BY early_orders DESC"),
    (S, "Number of orders by month name in 2024",
     "SELECT monthname(o.order_date) AS month_name, COUNT(*) AS order_count FROM orders o WHERE year(o.order_date) = 2024 GROUP BY 1, month(o.order_date) ORDER BY month(o.order_date)"),
    (S, "Revenue by ISO week number in 2025",
     "SELECT weekofyear(o.order_date) AS iso_week, SUM(o.revenue) AS total_revenue FROM orders o WHERE year(o.order_date) = 2025 GROUP BY 1 ORDER BY 1"),
    (LAKE, "Average tenure in days of employees as of 2026-12-01, by department",
     "SELECT d.department_name, AVG(date_diff('day', e.hire_date, DATE '2026-12-01')) AS avg_tenure_days FROM employees e JOIN departments d ON e.department_id = d.department_id GROUP BY 1 ORDER BY 2 DESC"),
    (LAKE, "Shifts worked on Saturdays or Sundays per employee city",
     "SELECT e.city, COUNT(*) AS weekend_shifts FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE dayofweek(a.work_date) IN (0, 6) GROUP BY e.city ORDER BY weekend_shifts DESC"),
    (LAKE, "Employees hired in the 365 days before 2025-06-30",
     "SELECT e.employee_id, e.full_name, e.hire_date FROM employees e WHERE e.hire_date > DATE '2025-06-30' - INTERVAL 365 DAY AND e.hire_date <= DATE '2025-06-30' ORDER BY e.hire_date"),
    (WH, "Average payment terms in days, from issue date to due date, by customer",
     "SELECT i.customer, AVG(date_diff('day', i.issue_date, i.due_date)) AS avg_terms_days FROM invoices i GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Invoices issued on the last day of a month",
     "SELECT i.invoice_id, i.customer, i.issue_date FROM invoices i WHERE i.issue_date = last_day(i.issue_date) ORDER BY i.issue_date"),
    (WH, "Total payments received for each weekday name",
     "SELECT dayname(p.paid_date) AS weekday, SUM(p.amount) AS total_paid FROM payments p GROUP BY 1, dayofweek(p.paid_date) ORDER BY dayofweek(p.paid_date)"),
    (UP, "Tickets opened on weekends, by priority",
     "SELECT t.priority, COUNT(*) AS weekend_tickets FROM support_tickets t WHERE dayofweek(t.opened_date) IN (0, 6) GROUP BY t.priority ORDER BY weekend_tickets DESC"),
    (UP, "Average daily sessions for /signup by day of the week",
     "SELECT dayname(w.visit_date) AS weekday, AVG(w.day_sessions) AS avg_sessions FROM (SELECT visit_date, SUM(sessions) AS day_sessions FROM web_traffic WHERE page = '/signup' GROUP BY visit_date) w GROUP BY 1, dayofweek(w.visit_date) ORDER BY dayofweek(w.visit_date)"),
]

# ----------------------------------------------------------------------------- repair examples
WRONG_COL = {
    "revenue": "amount", "amount": "total_amount", "order_date": "date", "customer_name": "name",
    "hours_worked": "hours", "monthly_salary": "salary", "sessions": "session_count",
    "opened_date": "created_date", "close_date": "closed_date", "resolution_hours": "resolution_time",
    "department_name": "name", "category": "product_category", "region": "customer_region",
    "issue_date": "invoice_date", "paid_date": "payment_date", "csat_score": "csat", "visit_date": "date",
    "stage": "status", "segment": "customer_segment", "work_date": "date", "hire_date": "start_date",
}
FOREIGN = [  # (regex on correct SQL, replacement): other databases' spellings that DuckDB rejects
    (r"CAST\((\w+\.close_date) AS DATE\)", r"date_parse(\1, '%Y-%m-%d')"),
    (r"date_trunc\('month', ([\w.()' ]+?)\)", r"DATE_FORMAT(\1, '%Y-%m')"),
    (r"date_trunc\('quarter', ([\w.()' ]+?)\)", r"TRUNC(\1, 'Q')"),
    (r"date_trunc\('week', ([\w.()' ]+?)\)", r"DATE_TRUNC(\1, WEEK)"),
    (r"date_diff\('day', ", r"DATEDIFF(day, "),
    (r"\byear\(([\w.]+)\)", r"DATEPART(year, \1)"),
    (r"\bmonthname\(", r"to_char_month("),
]


def corruptions(sql):
    """Yield (kind, broken_sql) candidates for one correct query."""
    for m in re.finditer(r"\b([a-z]\w*)\.(\w+)\b", sql):
        if m.group(2) in WRONG_COL:
            yield "wrong column", sql[: m.start(2)] + WRONG_COL[m.group(2)] + sql[m.end(2):]
            break
    for pat, rep in FOREIGN:
        broken = re.sub(pat, rep, sql, count=1)
        if broken != sql:
            yield "non-DuckDB function", broken
    if "CAST(" in sql and "close_date AS DATE)" in sql:
        yield "string date without cast", re.sub(r"CAST\((\w+\.close_date) AS DATE\)", r"\1", sql)
    g = re.search(r"GROUP BY ([^()]*?)(?= ORDER BY| HAVING|$)", sql)
    if g and "," in g.group(1):
        keys = [k.strip() for k in g.group(1).split(",")]
        yield "missing GROUP BY column", sql[: g.start(1)] + ", ".join(keys[:-1]) + sql[g.end(1):]
    if " JOIN " in sql:
        m = re.search(r"\b[a-z]\.(\w+_id)\b", sql)
        if m:
            yield "ambiguous column", sql[: m.start()] + m.group(1) + sql[m.end():]


def repair_examples(own, dbs, schema):
    by_kind: dict[str, list] = {}
    for r in own:
        src, q, sql = r["_src"], r["_q"], r["messages"][-1]["content"]
        for kind, broken in corruptions(sql):
            ok, _df, err = dbs[src].execute_query(broken)
            if ok or not err:
                continue  # only mistakes DuckDB really rejects
            by_kind.setdefault(kind, []).append({"messages": [
                {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
                {"role": "user", "content": prompts.remediation_prompt(q, broken, err)},
                {"role": "assistant", "content": sql},
            ], "_q": q, "_src": src, "_kind": kind})
    for v in by_kind.values():
        rng.shuffle(v)
    picked = []  # round-robin over kinds so no single mistake dominates
    while len(picked) < N_REPAIR and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < N_REPAIR:
                picked.append(by_kind[kind].pop())
    return picked


# ----------------------------------------------------------------------------- guard, public, main
def test_answers():
    """Answers to every test question: 4B's checked example answers, then each hard and held-out
    reference (all accepted alternatives for values_any questions)."""
    rows = json.loads((HERE / "qwen3_4b.json").read_text())["rows"]
    ans = {r["question"]: pl.read_csv(io.StringIO(r["full"]), infer_schema_length=0) for r in rows if r["kind"] == "example"}
    for h in v1.HARD + HELDOUT:
        db = DuckDBEngine(h["src"])
        for i, sql in enumerate(h.get("alts") or [h["ref"]]):
            df = db._con.sql(sql).pl()
            ans[h["q"] if i == 0 else f"{h['q']} #{i}"] = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
    return ans


def public_pairs():
    """Public pairs already filtered into v1's ft_data: rows whose schema isn't one of the app's datasets."""
    own_schemas = {DuckDBEngine(s).get_schema_context() for s in (S, LAKE, WH, CRM, UP)}
    rows = []
    for name in ("train", "valid"):
        for line in (HERE / "ft_data" / f"{name}.jsonl").read_text().splitlines():
            m = json.loads(line)["messages"]
            if not any(s in m[0]["content"] for s in own_schemas):
                rows.append({"messages": m, "_q": m[1]["content"], "_src": "public"})
    rng.shuffle(rows)
    return rows[:N_PUBLIC], len(rows)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    answers = test_answers()
    dbs, schema = {}, {}
    own, rejected = [], []
    groups = [("v1 templates", v1.gen_templates()), ("v1 hand", v1.HAND), ("time period", time_period_pairs()),
              ("rate", rate_pairs()), ("anti-join / DuckDB date", HAND2)]
    for group, pairs in groups:
        for src, q, sql in pairs:
            db = dbs.setdefault(src, DuckDBEngine(src))
            schema.setdefault(src, db.get_schema_context())
            ok, df, err = db.execute_query(sql)
            if not ok:
                rejected.append((group, q, f"SQL error: {err}"))
                continue
            df = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
            why = v1.leaks(q, df, answers)
            if why:
                rejected.append((group, q, why))
                continue
            own.append({"messages": [
                {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
                {"role": "user", "content": prompts.sql_user_prompt(q)},
                {"role": "assistant", "content": sql},
            ], "_q": q, "_src": src, "_group": group})

    repairs = repair_examples(own, dbs, schema)
    public, n_public_available = public_pairs()

    rows = own + repairs + public
    rng.shuffle(rows)
    n_valid = max(20, len(rows) // 12)
    valid, train = rows[:n_valid], rows[n_valid:]
    for name, part in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}) + "\n")
    counts = {
        "own": dict(Counter(r["_group"] for r in own)),
        "repair": dict(Counter(r["_kind"] for r in repairs)),
        "public": len(public),
        "train": len(train),
        "valid": len(valid),
    }
    (out / "manifest.json").write_text(json.dumps(
        {"counts": counts, "own": [(r["_group"], r["_src"], r["_q"]) for r in own],
         "repair": [(r["_kind"], r["_src"], r["_q"]) for r in repairs], "rejected": rejected}, indent=1))
    print(json.dumps(counts, indent=1))
    print(f"public pairs available from v1: {n_public_available}")
    for group, q, why in rejected:
        print(f"  rejected [{group}]: {q} -- {why}")


if __name__ == "__main__":
    main(sys.argv[1])
