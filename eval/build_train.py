"""Build LoRA training data: own DuckDB pairs on the app's datasets + a public sql-create-context sample.

Writes <out>/train.jsonl and <out>/valid.jsonl in mlx-lm chat format. Run from the repo root:
    .venv/bin/python -I <this file> <out_dir>
"""

from __future__ import annotations

import io
import itertools
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))

import duckdb  # noqa: E402
import polars as pl  # noqa: E402

from agent import prompts  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402
from grade import col_sets  # noqa: E402
from hard_questions import HARD  # noqa: E402

random.seed(7)
N_PUBLIC = 300

# ----------------------------------------------------------------------------- templates
# dims: (phrase, select-expr, alias, joins, is_time)
# measures: (phrase, expr, alias)
# filters: (phrase, where, joins, excluded-dim-alias)
SPECS = {
    "data/sample": {
        "base": "orders o",
        "joins": {
            "c": "JOIN customers c ON o.customer_id = c.customer_id",
            "p": "JOIN products p ON o.product_id = p.product_id",
        },
        "dims": [
            ("status", "o.status", "status", "", False),
            ("customer region", "c.region", "region", "c", False),
            ("customer segment", "c.segment", "segment", "c", False),
            ("product category", "p.category", "category", "p", False),
            ("year of order_date", "year(o.order_date)", "order_year", "", True),
            ("quarter of order_date", "date_trunc('quarter', o.order_date)", "order_quarter", "", True),
            ("day of week of order_date", "dayname(o.order_date)", "day_of_week", "", True),
        ],
        "measures": [
            ("total revenue", "SUM(o.revenue)", "total_revenue"),
            ("average revenue per order", "AVG(o.revenue)", "avg_order_revenue"),
            ("total quantity sold", "SUM(o.quantity)", "total_quantity"),
            ("number of orders", "COUNT(*)", "order_count"),
            ("number of distinct customers", "COUNT(DISTINCT o.customer_id)", "customer_count"),
        ],
        "filters": [
            ("", "", "", None),
            (" for completed orders", "o.status = 'completed'", "", "status"),
            (" in 2024", "year(o.order_date) = 2024", "", "order_year"),
        ],
        "cap": 45,
    },
    "data/test/lake#emp": {
        "base": "employees e",
        "joins": {"d": "JOIN departments d ON e.department_id = d.department_id"},
        "dims": [
            ("city", "e.city", "city", "", False),
            ("department", "d.department_name", "department_name", "d", False),
            ("hire year", "year(e.hire_date)", "hire_year", "", True),
        ],
        "measures": [
            ("headcount", "COUNT(*)", "headcount"),
            ("average monthly salary", "AVG(e.monthly_salary)", "avg_monthly_salary"),
            ("total monthly payroll", "SUM(e.monthly_salary)", "total_monthly_payroll"),
            ("highest monthly salary", "MAX(e.monthly_salary)", "max_monthly_salary"),
            ("lowest monthly salary", "MIN(e.monthly_salary)", "min_monthly_salary"),
        ],
        "filters": [
            ("", "", "", None),
            (" for employees hired since 2023", "e.hire_date >= DATE '2023-01-01'", "", "hire_year"),
            (" in Chiang Mai", "e.city = 'Chiang Mai'", "", "city"),
        ],
        "cap": 22,
    },
    "data/test/lake#att": {
        "base": "attendance a",
        "joins": {
            "e": "JOIN employees e ON a.employee_id = e.employee_id",
            "d": "JOIN employees e ON a.employee_id = e.employee_id JOIN departments d ON e.department_id = d.department_id",
        },
        "dims": [
            ("month of work_date", "date_trunc('month', a.work_date)", "work_month", "", True),
            ("day of week of work_date", "dayname(a.work_date)", "day_of_week", "", True),
            ("employee city", "e.city", "city", "e", False),
            ("department", "d.department_name", "department_name", "d", False),
        ],
        "measures": [
            ("total hours worked", "SUM(a.hours_worked)", "total_hours"),
            ("average hours per shift", "AVG(a.hours_worked)", "avg_hours_per_shift"),
            ("number of shifts", "COUNT(*)", "shift_count"),
            ("number of distinct employees working", "COUNT(DISTINCT a.employee_id)", "employee_count"),
        ],
        "filters": [
            ("", "", "", None),
            (" for shifts longer than 8 hours", "a.hours_worked > 8", "", None),
        ],
        "cap": 20,
    },
    "data/test/warehouse.duckdb#inv": {
        "base": "invoices i",
        "joins": {},
        "dims": [
            ("customer", "i.customer", "customer", "", False),
            ("currency", "i.currency", "currency", "", False),
            ("quarter of issue_date", "date_trunc('quarter', i.issue_date)", "issue_quarter", "", True),
            ("year of issue_date", "year(i.issue_date)", "issue_year", "", True),
            ("month of due_date", "date_trunc('month', i.due_date)", "due_month", "", True),
        ],
        "measures": [
            ("total invoiced amount", "SUM(i.amount)", "total_invoiced"),
            ("number of invoices", "COUNT(*)", "invoice_count"),
            ("average invoice amount", "AVG(i.amount)", "avg_invoice_amount"),
            ("largest invoice amount", "MAX(i.amount)", "max_invoice_amount"),
        ],
        "filters": [
            ("", "", "", None),
            (" for invoices issued in 2026", "year(i.issue_date) = 2026", "", "issue_year"),
            (" for invoices over 100,000", "i.amount > 100000", "", None),
        ],
        "cap": 18,
    },
    "data/test/warehouse.duckdb#pay": {
        "base": "payments p",
        "joins": {"i": "JOIN invoices i ON p.invoice_id = i.invoice_id"},
        "dims": [
            ("month of paid_date", "date_trunc('month', p.paid_date)", "paid_month", "", True),
            ("year of paid_date", "year(p.paid_date)", "paid_year", "", True),
            ("customer", "i.customer", "customer", "i", False),
        ],
        "measures": [
            ("total amount paid", "SUM(p.amount)", "total_paid"),
            ("number of payments", "COUNT(*)", "payment_count"),
            ("average payment amount", "AVG(p.amount)", "avg_payment"),
        ],
        "filters": [("", "", "", None)],
        "cap": 8,
    },
    "data/test/crm.sqlite": {
        "base": "deals dl",
        "joins": {"a": "JOIN accounts a ON dl.account_id = a.account_id"},
        "dims": [
            ("owner", "dl.owner", "owner", "", False),
            ("stage", "dl.stage", "stage", "", False),
            ("account industry", "a.industry", "industry", "a", False),
            ("account country", "a.country", "country", "a", False),
        ],
        "measures": [
            ("number of deals", "COUNT(*)", "deal_count"),
            ("total deal amount", "SUM(dl.amount)", "total_amount"),
            ("average deal amount", "AVG(dl.amount)", "avg_amount"),
            ("largest deal amount", "MAX(dl.amount)", "max_amount"),
        ],
        "filters": [
            ("", "", "", None),
            (" for open deals (Prospecting, Proposal or Negotiation)",
             "dl.stage IN ('Prospecting', 'Proposal', 'Negotiation')", "", "stage"),
            (" for Closed Lost deals", "dl.stage = 'Closed Lost'", "", "stage"),
        ],
        "cap": 20,
    },
    "data/test/upload_me#tix": {
        "base": "support_tickets t",
        "joins": {},
        "dims": [
            ("channel", "t.channel", "channel", "", False),
            ("priority", "t.priority", "priority", "", False),
            ("month of opened_date", "date_trunc('month', t.opened_date)", "opened_month", "", True),
            ("day of week of opened_date", "dayname(t.opened_date)", "day_of_week", "", True),
        ],
        "measures": [
            ("number of tickets", "COUNT(*)", "ticket_count"),
            ("average resolution hours", "AVG(t.resolution_hours)", "avg_resolution_hours"),
            ("longest resolution hours", "MAX(t.resolution_hours)", "max_resolution_hours"),
            ("average CSAT score", "AVG(t.csat_score)", "avg_csat"),
        ],
        "filters": [
            ("", "", "", None),
            (" for high priority tickets", "t.priority = 'high'", "", "priority"),
            (" for tickets with a CSAT score below 3", "t.csat_score < 3", "", None),
        ],
        "cap": 22,
    },
    "data/test/upload_me#web": {
        "base": "web_traffic w",
        "joins": {},
        "dims": [
            ("page", "w.page", "page", "", False),
            ("source", "w.source", "source", "", False),
            ("month of visit_date", "date_trunc('month', w.visit_date)", "visit_month", "", True),
            ("day of week of visit_date", "dayname(w.visit_date)", "day_of_week", "", True),
        ],
        "measures": [
            ("total sessions", "SUM(w.sessions)", "total_sessions"),
            ("average bounce rate", "AVG(w.bounce_rate)", "avg_bounce_rate"),
        ],
        "filters": [
            ("", "", "", None),
            (" for traffic from google", "w.source = 'google'", "", "source"),
            (" for the /pricing page", "w.page = '/pricing'", "", "page"),
        ],
        "cap": 15,
    },
}

PHRASES = [
    ("{M} by {D}{F}", False),
    ("What is the {m} for each {d}{F}?", False),
    ("Show the {m} per {d}{F}, highest first", True),
    ("{M} by {D}{F}, sorted from highest to lowest", True),
]


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def join_sql(spec, keys):
    seen, parts = set(), []
    for k in keys:
        for clause in re.split(r"(?=JOIN )", spec["joins"][k]):
            if clause.strip() and clause.strip() not in seen:
                seen.add(clause.strip())
                parts.append(clause.strip())
    return " ".join(parts)


def gen_templates():
    out = []
    for key, spec in SPECS.items():
        src = key.split("#")[0]
        pool = []
        # one dimension
        for dim, meas, flt in itertools.product(spec["dims"], spec["measures"], spec["filters"]):
            if flt[3] == dim[2]:
                continue
            pool.append(([dim], meas, flt))
        # time x category (two dimensions), never on web_traffic (keeps the 'daily trend by source' test unseen)
        if not key.endswith("#web"):
            times = [d for d in spec["dims"] if d[4] and "day of week" not in d[0]]
            cats = [d for d in spec["dims"] if not d[4]]
            for t, c, meas in itertools.product(times, cats, spec["measures"]):
                pool.append(([t, c], meas, spec["filters"][0]))
        random.shuffle(pool)
        for dims, meas, flt in pool[: spec["cap"]]:
            tmpl, desc = random.choice(PHRASES)
            if len(dims) == 2:
                tmpl, desc = random.choice([("{M} by {D}", False), ("{M} per {d}", False)])
            dphrase = " and ".join(d[0] for d in dims)
            q = tmpl.format(M=cap(meas[0]), m=meas[0], D=dphrase, d=dphrase, F=flt[0])
            joins = join_sql(spec, [d[3] for d in dims if d[3]])
            sel = ", ".join(f"{d[1]} AS {d[2]}" for d in dims)
            grp = ", ".join(str(i + 1) for i in range(len(dims)))
            where = f"\nWHERE {flt[1]}" if flt[1] else ""
            order = f"{len(dims) + 1} DESC" if desc else grp
            sql = (f"SELECT {sel}, {meas[1]} AS {meas[2]}\nFROM {spec['base']}"
                   f"{(' ' + joins) if joins else ''}{where}\nGROUP BY {grp}\nORDER BY {order}")
            out.append((src, q, sql))
    return out


HAND = [
    # orders
    ("data/sample", "Top 5 products by total quantity sold",
     "SELECT p.product_name, SUM(o.quantity) AS total_quantity FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY p.product_name ORDER BY total_quantity DESC LIMIT 5"),
    ("data/sample", "Top 3 product categories by number of completed orders in 2025",
     "SELECT p.category, COUNT(*) AS completed_orders FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND year(o.order_date) = 2025 GROUP BY p.category ORDER BY completed_orders DESC LIMIT 3"),
    ("data/sample", "Running total of completed revenue by month in 2024",
     "WITH m AS (SELECT date_trunc('month', o.order_date) AS order_month, SUM(o.revenue) AS monthly_revenue FROM orders o WHERE o.status = 'completed' AND year(o.order_date) = 2024 GROUP BY 1) SELECT order_month, monthly_revenue, SUM(monthly_revenue) OVER (ORDER BY order_month) AS running_total FROM m ORDER BY order_month"),
    ("data/sample", "Rank customer regions by total revenue",
     "SELECT c.region, SUM(o.revenue) AS total_revenue, RANK() OVER (ORDER BY SUM(o.revenue) DESC) AS revenue_rank FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.region ORDER BY revenue_rank"),
    ("data/sample", "Share of total revenue by product category as a percentage",
     "SELECT p.category, 100.0 * SUM(o.revenue) / SUM(SUM(o.revenue)) OVER () AS revenue_share_pct FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY p.category ORDER BY revenue_share_pct DESC"),
    ("data/sample", "Which products have never been ordered?",
     "SELECT p.product_id, p.product_name FROM products p WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.product_id = p.product_id) ORDER BY p.product_id"),
    ("data/sample", "Customers with more than 50 orders",
     "SELECT c.customer_id, c.customer_name, COUNT(*) AS order_count FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.customer_id, c.customer_name HAVING COUNT(*) > 50 ORDER BY order_count DESC"),
    ("data/sample", "Average number of orders per customer by segment",
     "WITH per_customer AS (SELECT o.customer_id, COUNT(*) AS order_count FROM orders o GROUP BY o.customer_id) SELECT c.segment, AVG(pc.order_count) AS avg_orders_per_customer FROM per_customer pc JOIN customers c ON pc.customer_id = c.customer_id GROUP BY c.segment ORDER BY c.segment"),
    ("data/sample", "Best-selling product in each category by total revenue",
     "SELECT p.category, p.product_name, SUM(o.revenue) AS total_revenue FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY p.category, p.product_name QUALIFY ROW_NUMBER() OVER (PARTITION BY p.category ORDER BY SUM(o.revenue) DESC) = 1 ORDER BY p.category"),
    ("data/sample", "Revenue in 2024 and 2025 and the growth percentage by customer region",
     "SELECT c.region, SUM(o.revenue) FILTER (WHERE year(o.order_date) = 2024) AS revenue_2024, SUM(o.revenue) FILTER (WHERE year(o.order_date) = 2025) AS revenue_2025, 100.0 * (SUM(o.revenue) FILTER (WHERE year(o.order_date) = 2025) / SUM(o.revenue) FILTER (WHERE year(o.order_date) = 2024) - 1) AS growth_pct FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.region ORDER BY c.region"),
    ("data/sample", "Return rate by product category",
     "SELECT p.category, AVG(CASE WHEN o.status = 'returned' THEN 1.0 ELSE 0.0 END) AS return_rate FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY p.category ORDER BY return_rate DESC"),
    ("data/sample", "Number of new customers per month by signup_date",
     "SELECT date_trunc('month', c.signup_date) AS signup_month, COUNT(*) AS new_customers FROM customers c GROUP BY 1 ORDER BY 1"),
    ("data/sample", "First and last order date for each customer region",
     "SELECT c.region, MIN(o.order_date) AS first_order_date, MAX(o.order_date) AS last_order_date FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.region ORDER BY c.region"),
    ("data/sample", "Monthly revenue trend by customer segment",
     "SELECT date_trunc('month', o.order_date) AS order_month, c.segment, SUM(o.revenue) AS total_revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1, 2 ORDER BY 1, 2"),
    ("data/sample", "Products priced above the average unit price of their category",
     "SELECT p.product_name, p.category, p.unit_price FROM products p WHERE p.unit_price > (SELECT AVG(p2.unit_price) FROM products p2 WHERE p2.category = p.category) ORDER BY p.category, p.unit_price DESC"),
    # lake
    ("data/test/lake", "Employees earning more than the average monthly salary of their department",
     "SELECT e.full_name, d.department_name, e.monthly_salary FROM employees e JOIN departments d ON e.department_id = d.department_id WHERE e.monthly_salary > (SELECT AVG(e2.monthly_salary) FROM employees e2 WHERE e2.department_id = e.department_id) ORDER BY d.department_name, e.monthly_salary DESC"),
    ("data/test/lake", "Highest paid employee in each department",
     "SELECT d.department_name, e.full_name, e.monthly_salary FROM employees e JOIN departments d ON e.department_id = d.department_id QUALIFY ROW_NUMBER() OVER (PARTITION BY d.department_name ORDER BY e.monthly_salary DESC) = 1 ORDER BY d.department_name"),
    ("data/test/lake", "Which employees have no attendance records?",
     "SELECT e.employee_id, e.full_name FROM employees e WHERE NOT EXISTS (SELECT 1 FROM attendance a WHERE a.employee_id = e.employee_id) ORDER BY e.employee_id"),
    ("data/test/lake", "Week-over-week change in total hours worked",
     "WITH w AS (SELECT date_trunc('week', a.work_date) AS work_week, SUM(a.hours_worked) AS total_hours FROM attendance a GROUP BY 1) SELECT work_week, total_hours, total_hours - LAG(total_hours) OVER (ORDER BY work_week) AS change_from_previous_week FROM w ORDER BY work_week"),
    ("data/test/lake", "Cumulative hours worked by month of work_date",
     "WITH m AS (SELECT date_trunc('month', a.work_date) AS work_month, SUM(a.hours_worked) AS monthly_hours FROM attendance a GROUP BY 1) SELECT work_month, monthly_hours, SUM(monthly_hours) OVER (ORDER BY work_month) AS cumulative_hours FROM m ORDER BY work_month"),
    ("data/test/lake", "Top 5 employees by total hours worked, with their department",
     "SELECT e.full_name, d.department_name, SUM(a.hours_worked) AS total_hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id JOIN departments d ON e.department_id = d.department_id GROUP BY e.full_name, d.department_name ORDER BY total_hours DESC LIMIT 5"),
    ("data/test/lake", "Percentage of shifts longer than 9 hours by city",
     "SELECT e.city, 100.0 * AVG(CASE WHEN a.hours_worked > 9 THEN 1 ELSE 0 END) AS pct_long_shifts FROM attendance a JOIN employees e ON a.employee_id = e.employee_id GROUP BY e.city ORDER BY pct_long_shifts DESC"),
    ("data/test/lake", "Departments with more than 20 employees",
     "SELECT d.department_name, COUNT(*) AS headcount FROM employees e JOIN departments d ON e.department_id = d.department_id GROUP BY d.department_name HAVING COUNT(*) > 20 ORDER BY headcount DESC"),
    ("data/test/lake", "Salary band counts: under 50,000, 50,000 to 100,000, and over 100,000 per month",
     "SELECT CASE WHEN e.monthly_salary < 50000 THEN 'under 50,000' WHEN e.monthly_salary <= 100000 THEN '50,000 to 100,000' ELSE 'over 100,000' END AS salary_band, COUNT(*) AS employee_count FROM employees e GROUP BY 1 ORDER BY MIN(e.monthly_salary)"),
    # warehouse
    ("data/test/warehouse.duckdb", "Which invoices are fully paid?",
     "SELECT i.invoice_id, i.customer, i.amount, SUM(p.amount) AS total_paid FROM invoices i JOIN payments p ON i.invoice_id = p.invoice_id GROUP BY i.invoice_id, i.customer, i.amount HAVING SUM(p.amount) >= i.amount ORDER BY i.invoice_id"),
    ("data/test/warehouse.duckdb", "Unpaid invoices past their due date as of 2026-11-30, by customer",
     "SELECT i.customer, COUNT(*) AS overdue_invoices, SUM(i.amount) AS overdue_amount FROM invoices i WHERE i.due_date < DATE '2026-11-30' AND NOT EXISTS (SELECT 1 FROM payments p WHERE p.invoice_id = i.invoice_id) GROUP BY i.customer ORDER BY overdue_amount DESC"),
    ("data/test/warehouse.duckdb", "Payment coverage percentage by customer: total paid divided by total invoiced",
     "WITH inv AS (SELECT i.customer, SUM(i.amount) AS invoiced FROM invoices i GROUP BY i.customer), pay AS (SELECT i.customer, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY i.customer) SELECT inv.customer, 100.0 * COALESCE(pay.paid, 0) / inv.invoiced AS coverage_pct FROM inv LEFT JOIN pay ON inv.customer = pay.customer ORDER BY coverage_pct DESC"),
    ("data/test/warehouse.duckdb", "Monthly payments received and their running total by paid_date",
     "WITH m AS (SELECT date_trunc('month', p.paid_date) AS paid_month, SUM(p.amount) AS monthly_paid FROM payments p GROUP BY 1) SELECT paid_month, monthly_paid, SUM(monthly_paid) OVER (ORDER BY paid_month) AS running_total FROM m ORDER BY paid_month"),
    ("data/test/warehouse.duckdb", "Invoices that were paid after their due date",
     "SELECT i.invoice_id, i.customer, i.due_date, p.paid_date FROM invoices i JOIN payments p ON i.invoice_id = p.invoice_id WHERE p.paid_date > i.due_date ORDER BY i.invoice_id"),
    ("data/test/warehouse.duckdb", "Top 3 customers by number of invoices",
     "SELECT i.customer, COUNT(*) AS invoice_count FROM invoices i GROUP BY i.customer ORDER BY invoice_count DESC LIMIT 3"),
    # crm
    ("data/test/crm.sqlite", "Which accounts have no deals?",
     "SELECT a.account_id, a.name FROM accounts a WHERE NOT EXISTS (SELECT 1 FROM deals dl WHERE dl.account_id = a.account_id) ORDER BY a.account_id"),
    ("data/test/crm.sqlite", "Top 3 accounts by total deal amount, with their industry",
     "SELECT a.name, a.industry, SUM(dl.amount) AS total_amount FROM deals dl JOIN accounts a ON dl.account_id = a.account_id GROUP BY a.name, a.industry ORDER BY total_amount DESC LIMIT 3"),
    ("data/test/crm.sqlite", "Average deal amount by stage for Retail accounts",
     "SELECT dl.stage, AVG(dl.amount) AS avg_amount FROM deals dl JOIN accounts a ON dl.account_id = a.account_id WHERE a.industry = 'Retail' GROUP BY dl.stage ORDER BY dl.stage"),
    ("data/test/crm.sqlite", "Share of total deal amount by stage as a percentage",
     "SELECT dl.stage, 100.0 * SUM(dl.amount) / SUM(SUM(dl.amount)) OVER () AS amount_share_pct FROM deals dl GROUP BY dl.stage ORDER BY amount_share_pct DESC"),
    ("data/test/crm.sqlite", "Largest deal for each owner",
     "SELECT dl.owner, dl.deal_id, dl.amount FROM deals dl QUALIFY ROW_NUMBER() OVER (PARTITION BY dl.owner ORDER BY dl.amount DESC) = 1 ORDER BY dl.owner"),
    ("data/test/crm.sqlite", "Number of deals with a close_date in 2026, by owner",
     "SELECT dl.owner, COUNT(*) AS deal_count FROM deals dl WHERE year(CAST(dl.close_date AS DATE)) = 2026 GROUP BY dl.owner ORDER BY deal_count DESC"),
    ("data/test/crm.sqlite", "Accounts with more than 5 deals",
     "SELECT a.name, COUNT(*) AS deal_count FROM deals dl JOIN accounts a ON dl.account_id = a.account_id GROUP BY a.name HAVING COUNT(*) > 5 ORDER BY deal_count DESC"),
    # upload_me
    ("data/test/upload_me", "Median resolution hours by channel",
     "SELECT t.channel, MEDIAN(t.resolution_hours) AS median_resolution_hours FROM support_tickets t GROUP BY t.channel ORDER BY median_resolution_hours"),
    ("data/test/upload_me", "Tickets whose resolution time is above the average for their priority",
     "SELECT t.ticket_id, t.priority, t.resolution_hours FROM support_tickets t WHERE t.resolution_hours > (SELECT AVG(t2.resolution_hours) FROM support_tickets t2 WHERE t2.priority = t.priority) ORDER BY t.priority, t.resolution_hours DESC"),
    ("data/test/upload_me", "Month-over-month change in ticket count by opened_date",
     "WITH m AS (SELECT date_trunc('month', t.opened_date) AS opened_month, COUNT(*) AS ticket_count FROM support_tickets t GROUP BY 1) SELECT opened_month, ticket_count, ticket_count - LAG(ticket_count) OVER (ORDER BY opened_month) AS change_from_previous_month FROM m ORDER BY opened_month"),
    ("data/test/upload_me", "Number of tickets for each CSAT score",
     "SELECT t.csat_score, COUNT(*) AS ticket_count FROM support_tickets t GROUP BY t.csat_score ORDER BY t.csat_score"),
    ("data/test/upload_me", "Page with the highest average bounce rate for each source",
     "SELECT w.source, w.page, AVG(w.bounce_rate) AS avg_bounce_rate FROM web_traffic w GROUP BY w.source, w.page QUALIFY ROW_NUMBER() OVER (PARTITION BY w.source ORDER BY AVG(w.bounce_rate) DESC) = 1 ORDER BY w.source"),
    ("data/test/upload_me", "Running total of sessions by week of visit_date",
     "WITH wk AS (SELECT date_trunc('week', w.visit_date) AS visit_week, SUM(w.sessions) AS weekly_sessions FROM web_traffic w GROUP BY 1) SELECT visit_week, weekly_sessions, SUM(weekly_sessions) OVER (ORDER BY visit_week) AS running_total FROM wk ORDER BY visit_week"),
    ("data/test/upload_me", "Share of total sessions by source as a percentage",
     "SELECT w.source, 100.0 * SUM(w.sessions) / SUM(SUM(w.sessions)) OVER () AS session_share_pct FROM web_traffic w GROUP BY w.source ORDER BY session_share_pct DESC"),
    ("data/test/upload_me", "Days where total sessions exceeded 5000",
     "SELECT w.visit_date, SUM(w.sessions) AS total_sessions FROM web_traffic w GROUP BY w.visit_date HAVING SUM(w.sessions) > 5000 ORDER BY w.visit_date"),
    ("data/test/upload_me", "Monthly ticket volume trend by channel",
     "SELECT date_trunc('month', t.opened_date) AS opened_month, t.channel, COUNT(*) AS ticket_count FROM support_tickets t GROUP BY 1, 2 ORDER BY 1, 2"),
    ("data/test/upload_me", "Percentage of tickets with a CSAT score of 5 for each channel",
     "SELECT t.channel, 100.0 * AVG(CASE WHEN t.csat_score = 5 THEN 1 ELSE 0 END) AS pct_csat_5 FROM support_tickets t GROUP BY t.channel ORDER BY pct_csat_5 DESC"),
]

# ----------------------------------------------------------------------------- leakage guard
def test_answers():
    """Correct answers to the 43 test questions: 4B's (all 33 examples judged correct) + references."""
    rows = json.loads((HERE / "qwen3_4b.json").read_text())["rows"]
    ans = {r["question"]: pl.read_csv(io.StringIO(r["full"]), infer_schema_length=0) for r in rows if r["kind"] == "example"}
    for h in HARD:
        ans[h["q"]] = pl.read_csv(io.StringIO(DuckDBEngine(h["src"])._con.sql(h["ref"]).pl().write_csv()), infer_schema_length=0)
    return ans


def words(s):
    return set(re.findall(r"[a-z0-9_/]+", s.lower())) - {"the", "by", "of", "for", "a", "in", "and", "each", "per", "what", "is"}


def leaks(q, df, answers):
    qw = words(q)
    for tq, tdf in answers.items():
        tw = words(tq)
        if qw and tw and len(qw & tw) / len(qw | tw) >= 0.6:
            return f"wording ~ {tq!r}"
        if df.height == tdf.height and tdf.height > 0:
            got = col_sets(df)
            if all(w in got for w in col_sets(tdf)):
                return f"same result as {tq!r}"
    return None


# ----------------------------------------------------------------------------- main
def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    answers = test_answers()
    dbs, schema = {}, {}
    own, rejected = [], []
    for src, q, sql in gen_templates() + HAND:
        db = dbs.setdefault(src, DuckDBEngine(src))
        schema.setdefault(src, db.get_schema_context())
        ok, df, err = db.execute_query(sql)
        if not ok:
            rejected.append((q, f"SQL error: {err}"))
            continue
        df = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
        why = leaks(q, df, answers)
        if why:
            rejected.append((q, why))
            continue
        own.append({"messages": [
            {"role": "system", "content": prompts.sql_system_prompt(schema[src])},
            {"role": "user", "content": prompts.sql_user_prompt(q)},
            {"role": "assistant", "content": sql},
        ], "_q": q, "_src": src})

    # public sample: keep only pairs DuckDB accepts against the given CREATE TABLEs
    data = json.loads((HERE / "public_data" / "sql_create_context_v4.json").read_text())
    random.shuffle(data)
    rich = lambda a: bool(re.search(r"\b(JOIN|GROUP BY|ORDER BY|HAVING)\b", a, re.I))  # noqa: E731
    want = {True: N_PUBLIC // 2, False: N_PUBLIC - N_PUBLIC // 2}
    public = []
    for d in data:
        k = rich(d["answer"])
        if want[k] == 0:
            continue
        con = duckdb.connect(":memory:")
        try:
            for stmt in d["context"].split(";"):
                if stmt.strip():
                    con.execute(stmt)
            con.execute(d["answer"])
        except Exception:  # noqa: BLE001
            continue
        finally:
            con.close()
        ctx = ";\n\n".join(s.strip() for s in d["context"].split(";") if s.strip()) + ";"
        public.append({"messages": [
            {"role": "system", "content": prompts.sql_system_prompt(ctx)},
            {"role": "user", "content": prompts.sql_user_prompt(d["question"])},
            {"role": "assistant", "content": d["answer"]},
        ], "_q": d["question"], "_src": "public"})
        want[k] -= 1
        if not any(want.values()):
            break

    rows = own + public
    random.shuffle(rows)
    n_valid = max(20, len(rows) // 12)
    valid, train = rows[:n_valid], rows[n_valid:]
    for name, part in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}) + "\n")
    (out / "manifest.json").write_text(json.dumps(
        {"own": [(r["_src"], r["_q"]) for r in own], "public": len(public), "rejected": rejected}, indent=1))
    print(f"own pairs: {len(own)} (rejected {len(rejected)}), public: {len(public)}; train {len(train)}, valid {len(valid)}")
    for q, why in rejected:
        print("  rejected:", q, "--", why)


if __name__ == "__main__":
    main(sys.argv[1])
