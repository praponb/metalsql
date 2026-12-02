"""Build v3 LoRA training data (Qwen3-4B, 2026-12-02): v2's data rebuilt with the app's current prompt,
plus pairs aimed at what the app model still gets wrong after PR #8.

- Prompt: every system prompt comes from ``DuckDBEngine.get_schema_context()``, which since PR #8 lists
  category values and notes text dates. v2 was built before that, so its prompts no longer matched the app.
- New own pairs:
  - window functions: running totals, change and percent change from the previous period, share of
    total, ranks and top N per group
  - rates whose denominator is filtered, in more wordings
  - "A but not B" and DuckDB date questions (date_diff, day of week, text dates)
  - one-to-many joins: aggregate each side before joining so nothing is counted twice
- Time-breakdown retries: the app's retry turn when a query drops the requested period
  (``agent.orchestrator._time_grain_error``) -> the SQL with the period.
- Kept from v2: v1 templates + hand pairs, time-period, rate and anti-join pairs, 150 fix-the-error
  examples, N_PUBLIC (default 100) public pairs.
- Consistency: an own pair is dropped if the app's time-breakdown check would reject its own answer.
- Leakage guard: v1's guard over the examples, hard, held-out and held-out 2 questions, with the wording
  threshold lowered from 0.6 to 0.5 (``WORDING_OVERLAP``).

    .venv/bin/python -I eval/build_train_v3.py eval/ft_data_v3
"""

from __future__ import annotations

import io
import itertools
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
from agent import prompts  # noqa: E402
from agent.orchestrator import _time_grain_error, missing_time_grains  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402
from heldout2_questions import HELDOUT2  # noqa: E402

rng = random.Random(23)
N_PUBLIC = int(os.environ.get("N_PUBLIC", "100"))
N_WINDOW, N_TIME_RETRY = 90, 50
WORDING_OVERLAP = 0.5
S, LAKE, WH, CRM, UP = v2.S, v2.LAKE, v2.WH, v2.CRM, v2.UP
ADJ = v2.ADJ


def period_expr(unit, dexpr):
    if unit == "day":
        return dexpr, "day"
    if unit == "year":
        return f"year({dexpr})", "year"
    return f"date_trunc('{unit}', {dexpr})", f"{unit}_start"


# ----------------------------------------------------------------------------- window functions over time
# (src, FROM ..., WHERE or "", date expression, measures [(phrase, expr, alias)], units)
WINDOW_TIME_SPECS = [
    (S, "orders o", "", "o.order_date",
     [("revenue", "SUM(o.revenue)", "revenue"), ("order count", "COUNT(*)", "order_count"),
      ("units sold", "SUM(o.quantity)", "units_sold")], ["month", "quarter"]),
    (S, "orders o", "o.status = 'completed'", "o.order_date",
     [("completed revenue", "SUM(o.revenue)", "completed_revenue")], ["quarter", "year"]),
    (S, "customers c", "", "c.signup_date",
     [("customer signups", "COUNT(*)", "signups")], ["month", "year"]),
    (LAKE, "attendance a", "", "a.work_date",
     [("hours worked", "SUM(a.hours_worked)", "hours_worked"), ("shift count", "COUNT(*)", "shifts")], ["week", "month"]),
    (LAKE, "employees e", "", "e.hire_date",
     [("hires", "COUNT(*)", "hires"), ("monthly payroll added by new hires", "SUM(e.monthly_salary)", "payroll_added")],
     ["quarter"]),
    (WH, "invoices i", "", "i.issue_date",
     [("invoiced amount", "SUM(i.amount)", "invoiced"), ("invoice count", "COUNT(*)", "invoices")], ["month", "quarter"]),
    (WH, "payments p", "", "p.paid_date",
     [("amount paid", "SUM(p.amount)", "paid"), ("payment count", "COUNT(*)", "payments")], ["week", "quarter"]),
    (CRM, "deals d", "", "CAST(d.close_date AS DATE)",
     [("deal amount", "SUM(d.amount)", "deal_amount"), ("deal count", "COUNT(*)", "deals")], ["month", "quarter", "year"]),
    (CRM, "deals d", "d.stage = 'Closed Won'", "CAST(d.close_date AS DATE)",
     [("won deal amount", "SUM(d.amount)", "won_amount")], ["quarter", "year"]),
    (UP, "support_tickets t", "", "t.opened_date",
     [("ticket count", "COUNT(*)", "tickets"), ("total resolution hours", "SUM(t.resolution_hours)", "resolution_hours")],
     ["week"]),
    (UP, "web_traffic w", "", "w.visit_date",
     [("sessions", "SUM(w.sessions)", "sessions")], ["day", "month"]),
    (UP, "web_traffic w", "w.page = '/pricing'", "w.visit_date",
     [("sessions on /pricing", "SUM(w.sessions)", "pricing_sessions")], ["week", "month"]),
]
RUNNING_WORDING = ["Running total of {m} by {unit}", "Cumulative {m} by {unit}", "{Adj} {m} with a running total"]
CHANGE_WORDING = ["{Unit}-over-{unit} change in {m}", "Change in {m} from one {unit} to the next"]
PCT_WORDING = ["Percentage change in {m} versus the previous {unit}", "{Unit}-over-{unit} growth in {m} as a percentage"]


def window_time_pairs():
    out = []
    for src, frm, where, dexpr, measures, units in WINDOW_TIME_SPECS:
        w = f" WHERE {where}" if where else ""
        for (mp, agg, alias), unit in itertools.product(measures, units):
            period, palias = period_expr(unit, dexpr)
            fmt = dict(m=mp, unit=unit, Unit=unit.capitalize(), Adj=ADJ[unit].capitalize())
            base = f"SELECT {period} AS {palias}, {agg} AS {alias}"
            tail = f" FROM {frm}{w} GROUP BY 1 ORDER BY 1"
            if "AVG" not in agg:
                out.append((src, rng.choice(RUNNING_WORDING).format(**fmt),
                            f"{base}, SUM({agg}) OVER (ORDER BY {period}) AS cumulative_{alias}{tail}"))
            prev = f"LAG({agg}) OVER (ORDER BY {period})"
            out.append((src, rng.choice(CHANGE_WORDING).format(**fmt), f"{base}, {agg} - {prev} AS change{tail}"))
            out.append((src, rng.choice(PCT_WORDING).format(**fmt),
                        f"{base}, 100.0 * ({agg} - {prev}) / {prev} AS pct_change{tail}"))
    return out


# ----------------------------------------------------------------------------- shares, ranks, top N per group
# (src, FROM ..., WHERE or "", dim phrase, dim expr, measure phrase, measure expr)
DIM_SPECS = [
    (S, "orders o JOIN customers c ON o.customer_id = c.customer_id", "", "customer region", "c.region",
     "revenue", "SUM(o.revenue)"),
    (S, "orders o JOIN products p ON o.product_id = p.product_id", "o.status = 'completed'", "product category",
     "p.category", "units sold on completed orders", "SUM(o.quantity)"),
    (LAKE, "attendance a JOIN employees e ON a.employee_id = e.employee_id", "", "city", "e.city",
     "hours worked", "SUM(a.hours_worked)"),
    (LAKE, "departments d", "", "department", "d.department_name", "annual budget", "SUM(d.annual_budget)"),
    (WH, "payments p JOIN invoices i ON p.invoice_id = i.invoice_id", "", "customer", "i.customer",
     "payments received", "SUM(p.amount)"),
    (CRM, "deals d JOIN accounts a ON d.account_id = a.account_id", "", "account industry", "a.industry",
     "pipeline amount", "SUM(d.amount)"),
    (CRM, "deals d", "d.stage NOT IN ('Closed Won', 'Closed Lost')", "owner", "d.owner",
     "open pipeline amount", "SUM(d.amount)"),
    (UP, "support_tickets t", "", "channel", "t.channel", "tickets", "COUNT(*)"),
    (UP, "web_traffic w", "", "page", "w.page", "sessions from google", "SUM(CASE WHEN w.source = 'google' THEN w.sessions ELSE 0 END)"),
]


def dim_window_pairs():
    out = []
    for src, frm, where, dp, dexpr, mp, agg in DIM_SPECS:
        w = f" WHERE {where}" if where else ""
        col = dp.split()[-1]
        out.append((src, f"Each {dp}'s share of total {mp}",
                    f"SELECT {dexpr} AS {col}, {agg} AS total, {agg} / SUM({agg}) OVER () AS share FROM {frm}{w} GROUP BY 1 ORDER BY 3 DESC"))
        out.append((src, f"{v1.cap(mp)} by {dp} as a percentage of the total",
                    f"SELECT {dexpr} AS {col}, 100.0 * {agg} / SUM({agg}) OVER () AS pct_of_total FROM {frm}{w} GROUP BY 1 ORDER BY 2 DESC"))
        out.append((src, f"Rank each {dp} by {mp}",
                    f"SELECT {dexpr} AS {col}, {agg} AS total, RANK() OVER (ORDER BY {agg} DESC) AS rank FROM {frm}{w} GROUP BY 1 ORDER BY 3"))
    return out


TOPN = [
    (S, "Top 3 customers by revenue in each region",
     "SELECT c.region, c.customer_name, SUM(o.revenue) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY SUM(o.revenue) DESC) <= 3 ORDER BY 1, 3 DESC"),
    (S, "The single product with the most units sold in each category",
     "SELECT p.category, p.product_name, SUM(o.quantity) AS units FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY p.category ORDER BY SUM(o.quantity) DESC) = 1 ORDER BY 1"),
    (S, "Two customers with the most orders in each segment",
     "SELECT c.segment, c.customer_name, COUNT(*) AS orders FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY c.segment ORDER BY COUNT(*) DESC) <= 2 ORDER BY 1, 3 DESC"),
    (S, "Each customer's revenue rank within their region",
     "SELECT c.region, c.customer_name, SUM(o.revenue) AS revenue, RANK() OVER (PARTITION BY c.region ORDER BY SUM(o.revenue) DESC) AS region_rank FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1, 2 ORDER BY 1, 4"),
    (LAKE, "Top 2 employees by total hours worked in each department",
     "SELECT d.department_name, e.full_name, SUM(a.hours_worked) AS hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id JOIN departments d ON e.department_id = d.department_id GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY d.department_name ORDER BY SUM(a.hours_worked) DESC) <= 2 ORDER BY 1, 3 DESC"),
    (LAKE, "Highest-paid employee in each city",
     "SELECT e.city, e.full_name, e.monthly_salary FROM employees e QUALIFY ROW_NUMBER() OVER (PARTITION BY e.city ORDER BY e.monthly_salary DESC) = 1 ORDER BY 1"),
    (LAKE, "Each employee's salary compared with their department average",
     "SELECT e.full_name, d.department_name, e.monthly_salary, AVG(e.monthly_salary) OVER (PARTITION BY e.department_id) AS dept_avg, e.monthly_salary - AVG(e.monthly_salary) OVER (PARTITION BY e.department_id) AS diff_from_avg FROM employees e JOIN departments d ON e.department_id = d.department_id ORDER BY 2, 5 DESC"),
    (WH, "Largest invoice for each customer",
     "SELECT i.customer, i.invoice_id, i.amount FROM invoices i QUALIFY ROW_NUMBER() OVER (PARTITION BY i.customer ORDER BY i.amount DESC) = 1 ORDER BY 3 DESC"),
    (WH, "Each customer's most recent payment date and amount",
     "SELECT i.customer, p.paid_date, p.amount FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id QUALIFY ROW_NUMBER() OVER (PARTITION BY i.customer ORDER BY p.paid_date DESC, p.payment_id DESC) = 1 ORDER BY 1"),
    (CRM, "Largest deal for each owner",
     "SELECT d.owner, d.deal_id, d.stage, d.amount FROM deals d QUALIFY ROW_NUMBER() OVER (PARTITION BY d.owner ORDER BY d.amount DESC) = 1 ORDER BY 4 DESC"),
    (CRM, "Top 2 accounts by Closed Won amount in each country",
     "SELECT a.country, a.name, SUM(d.amount) AS won_amount FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage = 'Closed Won' GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY a.country ORDER BY SUM(d.amount) DESC) <= 2 ORDER BY 1, 3 DESC"),
    (UP, "The page with the most sessions for each source",
     "SELECT w.source, w.page, SUM(w.sessions) AS sessions FROM web_traffic w GROUP BY 1, 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY w.source ORDER BY SUM(w.sessions) DESC) = 1 ORDER BY 1"),
    (UP, "Slowest ticket to resolve in each channel",
     "SELECT t.channel, t.ticket_id, t.priority, t.resolution_hours FROM support_tickets t QUALIFY ROW_NUMBER() OVER (PARTITION BY t.channel ORDER BY t.resolution_hours DESC) = 1 ORDER BY 4 DESC"),
    (UP, "7-day moving average of total daily sessions",
     "SELECT w.visit_date, SUM(w.sessions) AS sessions, AVG(SUM(w.sessions)) OVER (ORDER BY w.visit_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS moving_avg_7d FROM web_traffic w GROUP BY 1 ORDER BY 1"),
]

# ----------------------------------------------------------------------------- rates: filtered denominators
# (src, FROM ..., things, condition phrase, condition SQL, denominator filter, dims)
RATE_SPECS3 = [
    (S, "orders o JOIN customers c ON o.customer_id = c.customer_id", "orders from Enterprise customers",
     "cancelled", "o.status = 'cancelled'", "c.segment = 'Enterprise'", [("region", "c.region")]),
    (S, "orders o JOIN products p ON o.product_id = p.product_id", "orders placed in 2025", "returned",
     "o.status = 'returned'", "year(o.order_date) = 2025", [("product category", "p.category")]),
    (LAKE, "attendance a JOIN employees e ON a.employee_id = e.employee_id", "shifts worked in Tokyo",
     "longer than 9 hours", "a.hours_worked > 9", "e.city = 'Tokyo'", [("month", "date_trunc('month', a.work_date)")]),
    (LAKE, "employees e JOIN departments d ON e.department_id = d.department_id", "employees hired before 2023",
     "earning over 120,000 a month", "e.monthly_salary > 120000", "e.hire_date < DATE '2023-01-01'",
     [("department", "d.department_name")]),
    (WH, "payments p JOIN invoices i ON p.invoice_id = i.invoice_id", "payments on invoices issued in 2026",
     "paid on or before the due date", "p.paid_date <= i.due_date", "year(i.issue_date) = 2026", [("customer", "i.customer")]),
    (CRM, "deals d JOIN accounts a ON d.account_id = a.account_id", "open deals (not closed)", "worth more than 1,000,000",
     "d.amount > 1000000", "d.stage NOT IN ('Closed Won', 'Closed Lost')", [("account industry", "a.industry")]),
    (CRM, "deals d", "deals that were won or lost in 2026", "won", "d.stage = 'Closed Won'",
     "d.stage IN ('Closed Won', 'Closed Lost') AND year(CAST(d.close_date AS DATE)) = 2026", [("owner", "d.owner")]),
    (UP, "support_tickets t", "tickets with a low or medium priority", "resolved within 6 hours",
     "t.resolution_hours <= 6", "t.priority IN ('low', 'medium')", [("channel", "t.channel")]),
    (UP, "support_tickets t", "email tickets", "rated 5 for CSAT", "t.csat_score = 5", "t.channel = 'email'",
     [("priority", "t.priority")]),
    (UP, "web_traffic w", "days with google traffic to /blog", "with a bounce rate above 0.5", "w.bounce_rate > 0.5",
     "w.source = 'google' AND w.page = '/blog'", [("month", "date_trunc('month', w.visit_date)")]),
]
RATE_WORDING = [
    ("Among {things}, what percentage were {cond}, by {dim}?", True),
    ("Of the {things}, what share were {cond}, for each {dim}?", False),
    ("For {things} only: percentage {cond} by {dim}", True),
]


def rate_pairs3():
    out = []
    for src, frm, things, cond, cond_sql, denom, dims in RATE_SPECS3 + [s for s in v2.RATE_SPECS if s[5]]:
        for (dp, dexpr), (wording, pct) in itertools.product(dims, RATE_WORDING):
            q = wording.format(things=things, cond=cond, dim=dp)
            val = (f"100.0 * AVG(CASE WHEN {cond_sql} THEN 1.0 ELSE 0.0 END) AS pct" if pct
                   else f"AVG(CASE WHEN {cond_sql} THEN 1.0 ELSE 0.0 END) AS share")
            col = "month" if dp == "month" else dp.split()[-1]
            out.append((src, q, f"SELECT {dexpr} AS {col}, {val} FROM {frm} WHERE {denom} GROUP BY 1 ORDER BY 1"))
    return out


# ----------------------------------------------------------------------------- A but not B, dates, double counting
HAND3 = [
    # A but not B
    (S, "Customers who bought Audio products but never bought a Phone",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.customer_id = c.customer_id AND p.category = 'Audio') AND NOT EXISTS (SELECT 1 FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.customer_id = c.customer_id AND p.category = 'Phones') ORDER BY c.customer_id"),
    (S, "Customers with a cancelled order in 2025 but no cancelled order in 2024",
     "SELECT customer_id FROM orders WHERE status = 'cancelled' AND year(order_date) = 2025 EXCEPT SELECT customer_id FROM orders WHERE status = 'cancelled' AND year(order_date) = 2024 ORDER BY 1"),
    (S, "SMB customers in APAC who have never returned anything",
     "SELECT c.customer_id, c.customer_name FROM customers c WHERE c.segment = 'SMB' AND c.region = 'APAC' AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.status = 'returned') ORDER BY c.customer_id"),
    (S, "Products with returns in 2025 but none in 2024",
     "SELECT p.product_id, p.product_name FROM products p WHERE p.product_id IN (SELECT product_id FROM orders WHERE status = 'returned' AND year(order_date) = 2025 EXCEPT SELECT product_id FROM orders WHERE status = 'returned' AND year(order_date) = 2024) ORDER BY 1"),
    (LAKE, "Employees in Tokyo who never worked a shift shorter than 6 hours",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE e.city = 'Tokyo' AND NOT EXISTS (SELECT 1 FROM attendance a WHERE a.employee_id = e.employee_id AND a.hours_worked < 6) ORDER BY e.employee_id"),
    (LAKE, "Employees who worked a weekend shift in March 2026 but none in April 2026",
     "SELECT employee_id FROM attendance WHERE dayofweek(work_date) IN (0, 6) AND work_date >= DATE '2026-03-01' AND work_date < DATE '2026-04-01' EXCEPT SELECT employee_id FROM attendance WHERE dayofweek(work_date) IN (0, 6) AND work_date >= DATE '2026-04-01' AND work_date < DATE '2026-05-01' ORDER BY 1"),
    (WH, "Invoices issued in 2026 that are not fully paid yet",
     "SELECT i.invoice_id, i.customer, i.amount, COALESCE(SUM(p.amount), 0) AS paid FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2026 GROUP BY 1, 2, 3 HAVING COALESCE(SUM(p.amount), 0) < i.amount ORDER BY 1"),
    (WH, "Customers with a payment more than 20 days late in 2025 but none that late in 2026",
     "SELECT i.customer FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE date_diff('day', i.due_date, p.paid_date) > 20 AND year(p.paid_date) = 2025 EXCEPT SELECT i.customer FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE date_diff('day', i.due_date, p.paid_date) > 20 AND year(p.paid_date) = 2026 ORDER BY 1"),
    (CRM, "Accounts with a Proposal deal but no Negotiation deal",
     "SELECT a.account_id, a.name FROM accounts a WHERE EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND d.stage = 'Proposal') AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND d.stage = 'Negotiation') ORDER BY a.account_id"),
    (CRM, "Owners who have Fintech deals but no Retail deals",
     "SELECT DISTINCT d.owner FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE a.industry = 'Fintech' EXCEPT SELECT d.owner FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE a.industry = 'Retail' ORDER BY 1"),
    (CRM, "Accounts in Vietnam with no deals at all",
     "SELECT a.account_id, a.name FROM accounts a WHERE a.country = 'Vietnam' AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id) ORDER BY a.account_id"),
    (UP, "Sources that sent traffic to /docs but never to /signup with more than 800 sessions in a day",
     "SELECT DISTINCT w.source FROM web_traffic w WHERE w.page = '/docs' AND NOT EXISTS (SELECT 1 FROM web_traffic w2 WHERE w2.source = w.source AND w2.page = '/signup' AND w2.sessions > 800) ORDER BY 1"),
    (S, "Products with no returned orders in the second half of 2025",
     "SELECT p.product_id, p.product_name FROM products p WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.product_id = p.product_id AND o.status = 'returned' AND o.order_date >= DATE '2025-07-01' AND o.order_date < DATE '2026-01-01') ORDER BY 1"),
    (LAKE, "Bangkok employees with no shift over 11 hours in May 2026",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE e.city = 'Bangkok' AND NOT EXISTS (SELECT 1 FROM attendance a WHERE a.employee_id = e.employee_id AND a.hours_worked > 11 AND a.work_date >= DATE '2026-05-01' AND a.work_date < DATE '2026-06-01') ORDER BY 1"),
    (WH, "Invoices settled with exactly one payment",
     "SELECT i.invoice_id, i.customer FROM invoices i JOIN payments p ON p.invoice_id = i.invoice_id GROUP BY 1, 2 HAVING COUNT(*) = 1 ORDER BY 1"),
    (WH, "Siam Retail invoices issued in 2025 that never received a payment after the due date",
     "SELECT i.invoice_id FROM invoices i WHERE i.customer = 'Siam Retail' AND year(i.issue_date) = 2025 AND NOT EXISTS (SELECT 1 FROM payments p WHERE p.invoice_id = i.invoice_id AND p.paid_date > i.due_date) ORDER BY 1"),
    (CRM, "Japanese accounts without a Closed Won deal closing in 2026",
     "SELECT a.account_id, a.name FROM accounts a WHERE a.country = 'Japan' AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND d.stage = 'Closed Won' AND year(CAST(d.close_date AS DATE)) = 2026) ORDER BY 1"),
    (CRM, "Healthcare accounts with an open deal but no closed deals",
     "SELECT a.account_id, a.name FROM accounts a WHERE a.industry = 'Healthcare' AND EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND d.stage NOT IN ('Closed Won', 'Closed Lost')) AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = a.account_id AND d.stage IN ('Closed Won', 'Closed Lost')) ORDER BY 1"),
    (UP, "Sources that never had more than 880 sessions on /pricing in a single day",
     "SELECT DISTINCT w.source FROM web_traffic w WHERE NOT EXISTS (SELECT 1 FROM web_traffic w2 WHERE w2.source = w.source AND w2.page = '/pricing' AND w2.sessions > 880) ORDER BY 1"),
    (UP, "Pages with a facebook bounce rate above 0.7 on some day in April 2026 but on no day in May 2026",
     "SELECT page FROM web_traffic WHERE source = 'facebook' AND bounce_rate > 0.7 AND visit_date >= DATE '2026-04-01' AND visit_date < DATE '2026-05-01' EXCEPT SELECT page FROM web_traffic WHERE source = 'facebook' AND bounce_rate > 0.7 AND visit_date >= DATE '2026-05-01' AND visit_date < DATE '2026-06-01' ORDER BY 1"),
    (UP, "Channels where no urgent ticket was resolved in under 2 hours",
     "SELECT DISTINCT t.channel FROM support_tickets t WHERE NOT EXISTS (SELECT 1 FROM support_tickets t2 WHERE t2.channel = t.channel AND t2.priority = 'urgent' AND t2.resolution_hours < 2) ORDER BY 1"),
    # dates
    (S, "Orders placed on a Sunday, by product category",
     "SELECT p.category, COUNT(*) AS sunday_orders FROM orders o JOIN products p ON o.product_id = p.product_id WHERE dayofweek(o.order_date) = 0 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Average revenue per order for each day of the week",
     "SELECT dayname(o.order_date) AS weekday, AVG(o.revenue) AS avg_revenue FROM orders o GROUP BY 1, dayofweek(o.order_date) ORDER BY dayofweek(o.order_date)"),
    (S, "Days between each customer's signup and their most recent completed order",
     "SELECT c.customer_id, date_diff('day', c.signup_date, MAX(o.order_date)) AS days_since_signup FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.signup_date ORDER BY 1"),
    (LAKE, "Average shift length on Mondays versus other days",
     "SELECT CASE WHEN dayofweek(a.work_date) = 1 THEN 'Monday' ELSE 'Other days' END AS day_type, AVG(a.hours_worked) AS avg_hours FROM attendance a GROUP BY 1 ORDER BY 1"),
    (LAKE, "Years of service of each employee as of 2026-12-01",
     "SELECT e.employee_id, e.full_name, date_diff('year', e.hire_date, DATE '2026-12-01') AS years_of_service FROM employees e ORDER BY 3 DESC"),
    (WH, "Average days from invoice issue to the first payment, by customer",
     "WITH f AS (SELECT p.invoice_id, MIN(p.paid_date) AS first_paid FROM payments p GROUP BY 1) SELECT i.customer, AVG(date_diff('day', i.issue_date, f.first_paid)) AS avg_days_to_first_payment FROM invoices i JOIN f ON f.invoice_id = i.invoice_id GROUP BY 1 ORDER BY 2"),
    (WH, "Payments received on a Saturday or Sunday, per customer",
     "SELECT i.customer, COUNT(*) AS weekend_payments FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE dayofweek(p.paid_date) IN (0, 6) GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Number of deals closing on each weekday",
     "SELECT dayname(CAST(d.close_date AS DATE)) AS weekday, COUNT(*) AS deals FROM deals d GROUP BY 1, dayofweek(CAST(d.close_date AS DATE)) ORDER BY dayofweek(CAST(d.close_date AS DATE))"),
    (CRM, "Days remaining from 2026-12-01 to the close date of each open deal",
     "SELECT d.deal_id, d.stage, date_diff('day', DATE '2026-12-01', CAST(d.close_date AS DATE)) AS days_remaining FROM deals d WHERE d.stage NOT IN ('Closed Won', 'Closed Lost') ORDER BY 3"),
    (CRM, "Total Closed Lost amount by close quarter",
     "SELECT date_trunc('quarter', CAST(d.close_date AS DATE)) AS quarter_start, SUM(d.amount) AS lost_amount FROM deals d WHERE d.stage = 'Closed Lost' GROUP BY 1 ORDER BY 1"),
    (UP, "Average CSAT for tickets opened on Fridays, by channel",
     "SELECT t.channel, AVG(t.csat_score) AS avg_csat FROM support_tickets t WHERE dayofweek(t.opened_date) = 5 GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Average bounce rate on weekdays versus weekends, by page",
     "SELECT w.page, CASE WHEN dayofweek(w.visit_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, AVG(w.bounce_rate) AS avg_bounce_rate FROM web_traffic w GROUP BY 1, 2 ORDER BY 1, 2"),
    # one-to-many joins: aggregate each side first
    (WH, "Invoiced amount, paid amount and balance due for each invoice year",
     "WITH inv AS (SELECT year(issue_date) AS issue_year, SUM(amount) AS invoiced FROM invoices GROUP BY 1), paid AS (SELECT year(i.issue_date) AS issue_year, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY 1) SELECT inv.issue_year, inv.invoiced, COALESCE(paid.paid, 0) AS paid, inv.invoiced - COALESCE(paid.paid, 0) AS balance_due FROM inv LEFT JOIN paid ON paid.issue_year = inv.issue_year ORDER BY 1"),
    (WH, "Number of invoices and number of payments for each customer",
     "WITH inv AS (SELECT customer, COUNT(*) AS invoices FROM invoices GROUP BY 1), pay AS (SELECT i.customer, COUNT(*) AS payments FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY 1) SELECT inv.customer, inv.invoices, COALESCE(pay.payments, 0) AS payments FROM inv LEFT JOIN pay ON pay.customer = inv.customer ORDER BY 1"),
    (WH, "Balance still due on each invoice issued in 2025",
     "SELECT i.invoice_id, i.customer, i.amount - COALESCE(SUM(p.amount), 0) AS balance_due FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2025 GROUP BY i.invoice_id, i.customer, i.amount ORDER BY 3 DESC"),
    (LAKE, "Headcount and total hours worked per department",
     "WITH hc AS (SELECT department_id, COUNT(*) AS headcount FROM employees GROUP BY 1), h AS (SELECT e.department_id, SUM(a.hours_worked) AS hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id GROUP BY 1) SELECT d.department_name, hc.headcount, COALESCE(h.hours, 0) AS hours FROM departments d JOIN hc ON hc.department_id = d.department_id LEFT JOIN h ON h.department_id = d.department_id ORDER BY 1"),
    (LAKE, "Annual budget versus yearly salary cost for each department",
     "WITH s AS (SELECT department_id, 12 * SUM(monthly_salary) AS yearly_salary FROM employees GROUP BY 1) SELECT d.department_name, d.annual_budget, s.yearly_salary, d.annual_budget - s.yearly_salary AS headroom FROM departments d JOIN s ON s.department_id = d.department_id ORDER BY 4"),
    (S, "Number of customers and total revenue by region",
     "WITH c AS (SELECT region, COUNT(*) AS customers FROM customers GROUP BY 1), r AS (SELECT c.region, SUM(o.revenue) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1) SELECT c.region, c.customers, COALESCE(r.revenue, 0) AS revenue FROM c LEFT JOIN r ON r.region = c.region ORDER BY 3 DESC"),
    (CRM, "Number of accounts and total Closed Won amount per country",
     "WITH a AS (SELECT country, COUNT(*) AS accounts FROM accounts GROUP BY 1), w AS (SELECT a.country, SUM(d.amount) AS won_amount FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage = 'Closed Won' GROUP BY 1) SELECT a.country, a.accounts, COALESCE(w.won_amount, 0) AS won_amount FROM a LEFT JOIN w ON w.country = a.country ORDER BY 3 DESC"),
]


# ----------------------------------------------------------------------------- time-breakdown retries
def time_retry_candidates():
    """(src, question, sql without the period, correct sql) from v2's time-period specs."""
    out = []
    for src, frm, dexpr, measures, dims, units in v2.TIME_SPECS:
        for (mp, mexpr, malias), unit, (wording, uses_dim) in itertools.product(measures, units, v2.TIME_WORDING):
            for dim in (dims if uses_dim else [None]):
                period, palias = period_expr(unit, dexpr)
                q = wording.format(Adj=ADJ[unit].capitalize(), adj=ADJ[unit], M=v1.cap(mp), m=mp, unit=unit,
                                   d=dim[0] if dim else "")
                dcol = [f"{dim[1]} AS {dim[2]}"] if dim else []
                good = (f"SELECT {', '.join([f'{period} AS {palias}'] + dcol + [f'{mexpr} AS {malias}'])} FROM {frm} "
                        f"GROUP BY {'1, 2' if dim else '1'} ORDER BY {'1, 2' if dim else '1'}")
                bad = (f"SELECT {', '.join(dcol + [f'{mexpr} AS {malias}'])} FROM {frm}"
                       + (" GROUP BY 1 ORDER BY 2 DESC" if dim else ""))
                out.append((src, q, bad, good))
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------------------- guard and main
def test_answers():
    ans = v2.test_answers()
    for h in HELDOUT2:
        db = DuckDBEngine(h["src"])
        for i, sql in enumerate(h.get("alts") or [h["ref"]]):
            df = db._con.sql(sql).pl()
            ans[h["q"] if i == 0 else f"{h['q']} #{i}"] = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
    return ans


def leaks(q, df, answers):
    qw = v1.words(q)
    for tq, tdf in answers.items():
        tw = v1.words(tq.split(" #")[0])
        if qw and tw and len(qw & tw) / len(qw | tw) >= WORDING_OVERLAP:
            return f"wording ~ {tq!r}"
    return v1.leaks(q, df, answers)  # same-result check


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    answers = test_answers()
    dbs, schema = {}, {}
    own, rejected = [], []
    win_time = window_time_pairs()
    rng.shuffle(win_time)
    groups = [("v1 templates", v1.gen_templates()), ("v1 hand", v1.HAND), ("time period", v2.time_period_pairs()),
              ("rate", v2.rate_pairs()), ("anti-join / DuckDB date", v2.HAND2),
              ("window over time", win_time[:N_WINDOW]), ("share / rank", dim_window_pairs()), ("top N per group", TOPN),
              ("filtered rate", rate_pairs3()), ("v3 hand", HAND3)]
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
            why = leaks(q, sdf, answers)
            if why:
                rejected.append((group, q, why))
                continue
            seen.add(q)
            own.append({"messages": [
                {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
                {"role": "user", "content": prompts.sql_user_prompt(q)},
                {"role": "assistant", "content": sql},
            ], "_q": q, "_src": src, "_group": group})

    repairs = v2.repair_examples([r for r in own if r["_group"] != "top N per group"], dbs, schema)

    time_retries = []
    for src, q, bad, good in time_retry_candidates():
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
            continue  # the app would not retry this, or would reject the fix too
        if leaks(q, pl.read_csv(io.StringIO(df_good.write_csv()), infer_schema_length=0), answers):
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
        print(f"  rejected [{group}]: {q} -- {why}")


if __name__ == "__main__":
    main(sys.argv[1])
