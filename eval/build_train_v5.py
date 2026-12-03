"""Build v5 LoRA training data (Qwen3-4B, 2026-12-04): v4's foundation + 4 surgical fixes diagnosed
strictly from Round +1A's remaining dev-70 (hard + heldout + heldout2) failures, while keeping
heldout3 100% blind and guarded by the full 133-question leakage guard.

Targeted additions over v4:
1. Re-balance ``date_diff`` directionality: add explicit "days late / past due / after due_date"
   (``date_diff('day', due_date, paid_date)``) pairs so v4's "days early" pairs don't invert late math.
2. Concise rate phrasing ("win rate", "loss rate", "return rate", "completion rate" with filtered
   denominators) mapped cleanly to ``AVG(CASE WHEN ... THEN 1.0 ELSE 0.0 END)``.
3. Clean entity-ID-only ``EXCEPT`` queries (never including period/date/measure columns in ``EXCEPT``).
4. Per-record remaining balance (``LEFT JOIN ... GROUP BY id, amount HAVING amount - COALESCE(SUM(paid), 0) > 0``).

    .venv/bin/python -I eval/build_train_v5.py eval/ft_data_v5
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))

import polars as pl  # noqa: E402

import build_train as v1  # noqa: E402
import build_train_v2 as v2  # noqa: E402
import build_train_v3 as v3  # noqa: E402
import build_train_v4 as v4  # noqa: E402
from agent import prompts  # noqa: E402
from agent.orchestrator import _time_grain_error, missing_time_grains  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402

rng = random.Random(53)
N_PUBLIC = int(os.environ.get("N_PUBLIC", "100"))
N_WINDOW = 80
N_TIME_RETRY = 50
S, LAKE, WH, CRM, UP = v2.S, v2.LAKE, v2.WH, v2.CRM, v2.UP

# ----------------------------------------------------------------------------- v5 Group 1: late date_diff balance
LATE_DATE_DIFF = [
    (WH, "Average days overdue for settlements received past due_date, grouped by invoice year",
     "SELECT year(i.issue_date) AS issue_year, AVG(date_diff('day', i.due_date, p.paid_date)) AS avg_days_overdue FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date > i.due_date GROUP BY 1 ORDER BY 1"),
    (WH, "Count of settlements arriving more than 10 days past due_date, grouped by client",
     "SELECT i.customer, COUNT(*) AS very_late_payments FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE date_diff('day', i.due_date, p.paid_date) > 10 GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Count of settlements arriving more than 14 days after due_date, grouped by issue year",
     "SELECT year(i.issue_date) AS issue_year, COUNT(*) AS late_count FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE date_diff('day', i.due_date, p.paid_date) > 14 GROUP BY 1 ORDER BY 1"),
    (WH, "Maximum days overdue among late settlements, for each client",
     "SELECT i.customer, MAX(date_diff('day', i.due_date, p.paid_date)) AS max_days_overdue FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date > i.due_date GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Total dollar amount of settlements paid more than 5 days past due_date, by client",
     "SELECT i.customer, SUM(p.amount) AS late_paid_amount FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE date_diff('day', i.due_date, p.paid_date) > 5 GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Average days overdue for settlements on 2026 invoices paid after due_date, by client",
     "SELECT i.customer, AVG(date_diff('day', i.due_date, p.paid_date)) AS avg_days_overdue FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2026 AND p.paid_date > i.due_date GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Number of completed purchases placed more than 180 days after customer registration, by segment",
     "SELECT c.segment, COUNT(*) AS mature_orders FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' AND date_diff('day', c.signup_date, o.order_date) > 180 GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Count of opportunities closing more than 30 days past 2026-06-01, by stage",
     "SELECT stage, COUNT(*) AS deals FROM deals WHERE date_diff('day', DATE '2026-06-01', CAST(close_date AS DATE)) > 30 GROUP BY 1 ORDER BY 2 DESC"),
]

# ----------------------------------------------------------------------------- v5 Group 2: concise filtered rates
CONCISE_RATES = [
    (CRM, "Win rate by account country, counting only finalized deals (Closed Won or Closed Lost)",
     "SELECT a.country, AVG(CASE WHEN d.stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS win_rate FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage IN ('Closed Won', 'Closed Lost') GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Loss rate by deal owner, counting only closed opportunities",
     "SELECT owner, AVG(CASE WHEN stage = 'Closed Lost' THEN 1.0 ELSE 0.0 END) AS loss_rate FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Win rate by close year, counting only closed opportunities",
     "SELECT year(CAST(close_date AS DATE)) AS close_year, AVG(CASE WHEN stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS win_rate FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') GROUP BY 1 ORDER BY 1"),
    (S, "Completion rate by customer segment, counting only non-cancelled purchases",
     "SELECT c.segment, AVG(CASE WHEN o.status = 'completed' THEN 1.0 ELSE 0.0 END) AS completion_rate FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status IN ('completed', 'returned') GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Fast-resolution rate (under 6 hours) by support channel, counting only urgent and high tickets",
     "SELECT channel, AVG(CASE WHEN resolution_hours < 6 THEN 1.0 ELSE 0.0 END) AS fast_rate FROM support_tickets WHERE priority IN ('urgent', 'high') GROUP BY 1 ORDER BY 2 DESC"),
    (LAKE, "Long-shift rate (over 9 hours) by city, counting only weekday shifts",
     "SELECT e.city, AVG(CASE WHEN a.hours_worked > 9 THEN 1.0 ELSE 0.0 END) AS long_shift_rate FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE dayofweek(a.work_date) NOT IN (0, 6) GROUP BY 1 ORDER BY 2 DESC"),
]

# ----------------------------------------------------------------------------- v5 Group 3: clean entity-ID EXCEPT
CLEAN_EXCEPT = [
    (LAKE, "Staff who logged a shift over 9.5 hours in February 2026 but none over 9.5 hours in March 2026",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE e.employee_id IN (SELECT employee_id FROM attendance WHERE hours_worked > 9.5 AND work_date >= DATE '2026-02-01' AND work_date < DATE '2026-03-01' EXCEPT SELECT employee_id FROM attendance WHERE hours_worked > 9.5 AND work_date >= DATE '2026-03-01' AND work_date < DATE '2026-04-01') ORDER BY 1"),
    (LAKE, "Staff who logged a shift under 6.5 hours in January 2026 but none under 6.5 hours in June 2026",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE e.employee_id IN (SELECT employee_id FROM attendance WHERE hours_worked < 6.5 AND work_date >= DATE '2026-01-01' AND work_date < DATE '2026-02-01' EXCEPT SELECT employee_id FROM attendance WHERE hours_worked < 6.5 AND work_date >= DATE '2026-06-01' AND work_date < DATE '2026-07-01') ORDER BY 1"),
    (S, "Buyers who ordered Phones in 2024 but never ordered Accessories in 2024",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE c.customer_id IN (SELECT o.customer_id FROM orders o JOIN products p ON o.product_id = p.product_id WHERE p.category = 'Phones' AND year(o.order_date) = 2024 EXCEPT SELECT o.customer_id FROM orders o JOIN products p ON o.product_id = p.product_id WHERE p.category = 'Accessories' AND year(o.order_date) = 2024) ORDER BY 1"),
    (S, "Buyers with a completed purchase in Q3 2025 but no completed purchase in Q4 2025",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE c.customer_id IN (SELECT customer_id FROM orders WHERE status = 'completed' AND order_date >= DATE '2025-07-01' AND order_date < DATE '2025-10-01' EXCEPT SELECT customer_id FROM orders WHERE status = 'completed' AND order_date >= DATE '2025-10-01' AND order_date < DATE '2026-01-01') ORDER BY 1"),
    (CRM, "Organizations with a Closed Won deal in 2025 but no Closed Won deal in 2026",
     "SELECT a.account_id, a.name FROM accounts a WHERE a.account_id IN (SELECT account_id FROM deals WHERE stage = 'Closed Won' AND year(CAST(close_date AS DATE)) = 2025 EXCEPT SELECT account_id FROM deals WHERE stage = 'Closed Won' AND year(CAST(close_date AS DATE)) = 2026) ORDER BY 1"),
    (WH, "Clients who received an invoice over 200,000 in 2025 but none over 200,000 in 2026",
     "SELECT customer FROM invoices WHERE amount > 200000 AND year(issue_date) = 2025 EXCEPT SELECT customer FROM invoices WHERE amount > 200000 AND year(issue_date) = 2026 ORDER BY 1"),
]

# ----------------------------------------------------------------------------- v5 Group 4: per-record remaining balance
PER_RECORD_UNPAID = [
    (WH, "Remaining balance on each 2025 invoice that has not been settled in full",
     "SELECT i.invoice_id, i.customer, i.amount - COALESCE(SUM(p.amount), 0) AS remaining_balance FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2025 GROUP BY i.invoice_id, i.customer, i.amount HAVING i.amount - COALESCE(SUM(p.amount), 0) > 0.005 ORDER BY 3 DESC"),
    (WH, "Unsettled invoices over 150,000 showing invoice_id, client, billed amount, paid amount, and shortfall",
     "SELECT i.invoice_id, i.customer, i.amount AS billed, COALESCE(SUM(p.amount), 0) AS paid, i.amount - COALESCE(SUM(p.amount), 0) AS shortfall FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE i.amount > 150000 GROUP BY i.invoice_id, i.customer, i.amount HAVING i.amount - COALESCE(SUM(p.amount), 0) > 0.005 ORDER BY 5 DESC"),
    (WH, "Open balance remaining on each Acme Co invoice that is not fully settled",
     "SELECT i.invoice_id, i.issue_date, i.amount - COALESCE(SUM(p.amount), 0) AS open_balance FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE i.customer = 'Acme Co' GROUP BY i.invoice_id, i.issue_date, i.amount HAVING i.amount - COALESCE(SUM(p.amount), 0) > 0.005 ORDER BY 1"),
    (WH, "Count of unsettled (unpaid or partially paid) invoices per client in 2025",
     "WITH inv AS (SELECT i.invoice_id, i.customer, i.amount - COALESCE(SUM(p.amount), 0) AS due FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2025 GROUP BY i.invoice_id, i.customer, i.amount) SELECT customer, COUNT(*) AS unsettled_invoices FROM inv WHERE due > 0.005 GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Total shortfall across all partially paid or unpaid invoices issued in Q1 2026",
     "WITH inv AS (SELECT i.invoice_id, i.amount - COALESCE(SUM(p.amount), 0) AS due FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE i.issue_date >= DATE '2026-01-01' AND i.issue_date < DATE '2026-04-01' GROUP BY i.invoice_id, i.amount) SELECT SUM(due) AS total_shortfall FROM inv WHERE due > 0.005"),
]


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    answers = v4.test_answers()
    dbs, schema = {}, {}
    own, rejected = [], []

    win_time = v3.window_time_pairs()
    rng.shuffle(win_time)
    dim_win = v4.balanced_dim_window_pairs()

    groups = [
        ("v1 templates", v1.gen_templates()),
        ("v1 hand", v1.HAND),
        ("time period", v2.time_period_pairs()),
        ("rate", v2.rate_pairs()),
        ("anti-join / DuckDB date", v2.HAND2),
        ("window over time", win_time[:N_WINDOW]),
        ("share / rank", dim_win),
        ("top N per group", v3.TOPN),
        ("filtered rate", v3.rate_pairs3()),
        ("v3 hand", v3.HAND3),
        ("v4 ratio / weighted", v4.RATIO_WEIGHTED),
        ("v4 first/last entity", v4.FIRST_LAST_ENTITY),
        ("v4 1:N CTE", v4.ONE_TO_MANY_CTE),
        ("v4 date_diff / rate", v4.DATE_DIFF_AND_RATES),
        ("v4 anchors", v4.ANCHORS),
        ("v5 late date_diff", LATE_DATE_DIFF),
        ("v5 concise rates", CONCISE_RATES),
        ("v5 clean EXCEPT", CLEAN_EXCEPT),
        ("v5 per-record unpaid", PER_RECORD_UNPAID),
    ]
    seen = set()
    for group, pairs in groups:
        for src, q, sql in pairs:
            if q in seen:
                continue
            db = dbs.setdefault(src, DuckDBEngine(src))
            schema.setdefault(src, db.get_schema_context())
            ok, df, err = db.execute_query(sql)
            if not ok:
                rejected.append((group, q, f"SQL error: {err}"))
                continue
            if df.height == 0:
                rejected.append((group, q, "empty result"))
                continue
            if missing_time_grains(q, df, db.column_names()):
                rejected.append((group, q, "the app's time-breakdown check would reject this answer"))
                continue
            sdf = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
            why = v4.leaks(q, sdf, answers)
            if why:
                rejected.append((group, q, why))
                continue
            seen.add(q)
            own.append({"messages": [
                {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
                {"role": "user", "content": prompts.sql_user_prompt(q)},
                {"role": "assistant", "content": sql},
            ], "_q": q, "_src": src, "_group": group})

    repairs = v4.repair_examples_v4([r for r in own if r["_group"] != "top N per group"], dbs, schema)

    time_retries = []
    for src, q, bad, good in v3.time_retry_candidates():
        if len(time_retries) >= N_TIME_RETRY:
            break
        db = dbs.setdefault(src, DuckDBEngine(src))
        schema.setdefault(src, db.get_schema_context())
        ok_bad, df_bad, _ = db.execute_query(bad)
        ok_good, df_good, _ = db.execute_query(good)
        if not (ok_bad and ok_good):
            continue
        missing = missing_time_grains(q, df_bad, db.column_names())
        if not missing or missing_time_grains(q, df_good, db.column_names()):
            continue
        if v4.leaks(q, pl.read_csv(io.StringIO(df_good.write_csv()), infer_schema_length=0), answers):
            continue
        time_retries.append({"messages": [
            {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
            {"role": "user", "content": prompts.remediation_prompt(q, bad, _time_grain_error(missing))},
            {"role": "assistant", "content": good},
        ], "_q": q, "_src": src, "_kind": "time breakdown retry"})

    v2.N_PUBLIC = N_PUBLIC
    public, n_public_available = v2.public_pairs()

    rows = own + repairs + time_retries + public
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
        "time breakdown retry": len(time_retries),
        "public": len(public),
        "train": len(train),
        "valid": len(valid),
    }
    (out / "manifest.json").write_text(json.dumps(
        {"counts": counts, "own": [(r["_group"], r["_src"], r["_q"]) for r in own],
         "repair": [(r["_kind"], r["_src"], r["_q"]) for r in repairs + time_retries], "rejected": rejected}, indent=1))
    print(json.dumps(counts, indent=1))
    print(f"public pairs available from v1: {n_public_available}")
    for group, q, why in rejected:
        if group.startswith("v5"):
            print(f"  rejected [{group}]: {q} -- {why}")


if __name__ == "__main__":
    main(sys.argv[1])
