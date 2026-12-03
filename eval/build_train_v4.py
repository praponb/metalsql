"""Build v4 LoRA training data (Qwen3-4B, 2026-12-03): v3's foundation + targeted fixes for the
v3 multi-seed failures and regressions, guarded against all 133 test questions (including blind heldout3).

What changed from v3:
- De-bias ``share`` templates: cap ``v3.dim_window_pairs()`` from 27 down to 12 balanced pairs so the
  model stops blindly using ``SUM(x) / SUM(SUM(x)) OVER ()`` when asked for a ratio of two columns
  (e.g. salary share of annual budget).
- Add ratio-of-two-measures & weighted-average pairs (``SUM(x * w) / SUM(w)``, CTE column ratios).
- Add first/last event per entity CTE pairs (``WITH f AS (SELECT id, MIN(date) ... GROUP BY 1)``)
  to counter-balance v2's order-level ``within 30 days`` pair.
- Add 1:N pre-aggregated join & parent-attribute carry-through CTE pairs (protecting customer-level
  outstanding balance and parent attributes like ``annual_budget`` / ``unit_price``).
- Add contrastive ``date_diff`` directionality (early vs. late) and verb-phrased filtered-denominator
  rate pairs (keeping numerator CASE WHEN strictly narrower than WHERE).
- Add simple top-N and weekday/weekend anchor pairs to prevent regressions on basic queries.
- Add a 6th repair class (``ungrouped window aggregate``) so DuckDB's Binder Error on
  ``SUM(col) OVER (...)`` under ``GROUP BY`` is repaired to ``SUM(SUM(col)) OVER (...)``.
- Leakage guard covers all 133 test questions (EXAMPLES + HARD + HELDOUT + HELDOUT2 + HELDOUT3)
  using the fixed ``missing_time_grains()`` check and ``WORDING_OVERLAP = 0.5``.

    .venv/bin/python -I eval/build_train_v4.py eval/ft_data_v4
"""

from __future__ import annotations

import io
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
import build_train_v2 as v2  # noqa: E402
import build_train_v3 as v3  # noqa: E402
from agent import prompts  # noqa: E402
from agent.orchestrator import _time_grain_error, missing_time_grains  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402
from heldout3_questions import HELDOUT3  # noqa: E402

rng = random.Random(41)
N_PUBLIC = int(os.environ.get("N_PUBLIC", "100"))
N_WINDOW = 80
N_DIM_WINDOW = 12  # capped from 27 to prevent over-triggering SUM/OVER() on non-total shares
N_TIME_RETRY = 50
N_REPAIR = 180  # 6 balanced classes x ~30 each
WORDING_OVERLAP = 0.5
S, LAKE, WH, CRM, UP = v2.S, v2.LAKE, v2.WH, v2.CRM, v2.UP


# ----------------------------------------------------------------------------- Group A: ratios & weighted averages
RATIO_WEIGHTED = [
    # Weighted averages: SUM(metric * weight) / SUM(weight)
    (UP, "Bounce rate weighted by sessions for each month of 2026",
     "SELECT date_trunc('month', visit_date) AS month, SUM(bounce_rate * sessions) / SUM(sessions) AS weighted_bounce_rate FROM web_traffic WHERE year(visit_date) = 2026 GROUP BY 1 ORDER BY 1"),
    (UP, "Session-weighted bounce rate on weekdays versus weekends",
     "SELECT CASE WHEN dayofweek(visit_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, SUM(bounce_rate * sessions) / SUM(sessions) AS weighted_bounce_rate FROM web_traffic GROUP BY 1 ORDER BY 1"),
    (UP, "Bounce rate weighted by sessions for each source on the /pricing page",
     "SELECT source, SUM(bounce_rate * sessions) / SUM(sessions) AS weighted_bounce_rate FROM web_traffic WHERE page = '/pricing' GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Session-weighted average bounce rate by page for traffic from google",
     "SELECT page, SUM(bounce_rate * sessions) / SUM(sessions) AS weighted_bounce_rate FROM web_traffic WHERE source = 'google' GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Quantity-weighted average unit price of ordered products by customer region",
     "SELECT c.region, SUM(p.unit_price * o.quantity) / SUM(o.quantity) AS weighted_unit_price FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Effective revenue per unit sold (total revenue divided by total quantity) by customer segment",
     "SELECT c.segment, SUM(o.revenue) / SUM(o.quantity) AS revenue_per_unit FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Weighted average discount ratio (total revenue divided by list value unit_price * quantity) by category",
     "SELECT p.category, SUM(o.revenue) / SUM(p.unit_price * o.quantity) AS realized_ratio FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY 1 ORDER BY 2 DESC"),
    # Ratios of two measures (distinct from SUM/OVER() share of total)
    (S, "Returned revenue as a share of total order revenue by customer region",
     "SELECT c.region, SUM(CASE WHEN o.status = 'returned' THEN o.revenue ELSE 0 END) / SUM(o.revenue) AS returned_rev_share FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Cancelled revenue as a percentage of total order revenue by customer segment",
     "SELECT c.segment, 100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN o.revenue ELSE 0 END) / SUM(o.revenue) AS cancelled_rev_pct FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Closed Won amount as a share of total deal amount for each owner",
     "SELECT owner, SUM(CASE WHEN stage = 'Closed Won' THEN amount ELSE 0 END) / SUM(amount) AS won_amount_share FROM deals GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Open pipeline amount as a percentage of total deal amount by account industry",
     "SELECT a.industry, 100.0 * SUM(CASE WHEN d.stage NOT IN ('Closed Won', 'Closed Lost') THEN d.amount ELSE 0 END) / SUM(d.amount) AS open_share_pct FROM deals d JOIN accounts a ON d.account_id = a.account_id GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Payment collection rate (total paid divided by total invoiced) by invoice year",
     "WITH inv AS (SELECT year(issue_date) AS yr, SUM(amount) AS invoiced FROM invoices GROUP BY 1), pay AS (SELECT year(i.issue_date) AS yr, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY 1) SELECT inv.yr, COALESCE(pay.paid, 0) / inv.invoiced AS collection_rate FROM inv LEFT JOIN pay ON pay.yr = inv.yr ORDER BY 1"),
    (WH, "Percentage of invoiced amount still unpaid for each invoice year",
     "WITH inv AS (SELECT year(issue_date) AS yr, SUM(amount) AS invoiced FROM invoices GROUP BY 1), pay AS (SELECT year(i.issue_date) AS yr, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY 1) SELECT inv.yr, 100.0 * (inv.invoiced - COALESCE(pay.paid, 0)) / inv.invoiced AS unpaid_pct FROM inv LEFT JOIN pay ON pay.yr = inv.yr ORDER BY 1"),
    (LAKE, "Which department has the smallest ratio of annual salary cost to annual budget?",
     "WITH s AS (SELECT department_id, 12.0 * SUM(monthly_salary) AS annual_salary FROM employees GROUP BY 1) SELECT d.department_name, s.annual_salary / d.annual_budget AS budget_ratio FROM departments d JOIN s ON s.department_id = d.department_id ORDER BY 2 ASC LIMIT 1"),
    (LAKE, "Ratio of total headcount to annual budget (in millions) for each department",
     "WITH hc AS (SELECT department_id, COUNT(*) AS headcount FROM employees GROUP BY 1) SELECT d.department_name, hc.headcount / (d.annual_budget / 1000000.0) AS staff_per_million FROM departments d JOIN hc ON hc.department_id = d.department_id ORDER BY 2 DESC"),
    (LAKE, "Total monthly payroll divided by total hours worked in Q2 2026 by department",
     "WITH p AS (SELECT department_id, SUM(monthly_salary) AS payroll FROM employees GROUP BY 1), h AS (SELECT e.department_id, SUM(a.hours_worked) AS hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE a.work_date >= DATE '2026-04-01' AND a.work_date < DATE '2026-07-01' GROUP BY 1) SELECT d.department_name, p.payroll / h.hours AS payroll_per_hour FROM departments d JOIN p ON p.department_id = d.department_id JOIN h ON h.department_id = d.department_id ORDER BY 2 DESC"),
    (UP, "Resolution-hours-weighted average CSAT score for each support channel",
     "SELECT channel, SUM(csat_score * resolution_hours) / SUM(resolution_hours) AS weighted_csat FROM support_tickets GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Session-weighted bounce rate by quarter of visit_date",
     "SELECT date_trunc('quarter', visit_date) AS quarter, SUM(bounce_rate * sessions) / SUM(sessions) AS weighted_bounce_rate FROM web_traffic GROUP BY 1 ORDER BY 1"),
    (WH, "Amount-weighted average days from issue date to due date by customer",
     "SELECT customer, SUM(date_diff('day', issue_date, due_date) * amount) / SUM(amount) AS weighted_terms_days FROM invoices GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Proportion of pipeline dollars currently in Negotiation stage, by owner",
     "SELECT owner, SUM(CASE WHEN stage = 'Negotiation' THEN amount ELSE 0 END) / SUM(amount) AS negotiation_dollar_share FROM deals GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Closed Lost value divided by total pipeline value for each account industry",
     "SELECT a.industry, SUM(CASE WHEN d.stage = 'Closed Lost' THEN d.amount ELSE 0 END) / SUM(d.amount) AS lost_value_ratio FROM deals d JOIN accounts a ON d.account_id = a.account_id GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Completed order dollars as a fraction of gross order dollars by product category",
     "SELECT p.category, SUM(CASE WHEN o.status = 'completed' THEN o.revenue ELSE 0 END) / SUM(o.revenue) AS completed_dollar_fraction FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY 1 ORDER BY 2 DESC"),
]

# ----------------------------------------------------------------------------- Group B: first / last event per entity CTEs
FIRST_LAST_ENTITY = [
    (S, "Number of customers who placed their first order within 30 days of signing up, by region",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1) SELECT c.region, COUNT(*) AS fast_customers FROM customers c JOIN f ON f.customer_id = c.customer_id WHERE date_diff('day', c.signup_date, f.first_order) <= 30 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Number of customers who placed their first order within 90 days of signing up, by signup year",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1) SELECT year(c.signup_date) AS signup_year, COUNT(*) AS customers FROM customers c JOIN f ON f.customer_id = c.customer_id WHERE date_diff('day', c.signup_date, f.first_order) <= 90 GROUP BY 1 ORDER BY 1"),
    (S, "Average days from customer signup to first order, by customer segment",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1) SELECT c.segment, AVG(date_diff('day', c.signup_date, f.first_order)) AS avg_days_to_first_order FROM customers c JOIN f ON f.customer_id = c.customer_id GROUP BY 1 ORDER BY 2"),
    (S, "Average days from signup to first completed order, by signup year",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_completed FROM orders WHERE status = 'completed' GROUP BY 1) SELECT year(c.signup_date) AS signup_year, AVG(date_diff('day', c.signup_date, f.first_completed)) AS avg_days FROM customers c JOIN f ON f.customer_id = c.customer_id GROUP BY 1 ORDER BY 1"),
    (S, "How many customers placed their first returned order in 2025, by segment?",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_return FROM orders WHERE status = 'returned' GROUP BY 1) SELECT c.segment, COUNT(*) AS customers FROM customers c JOIN f ON f.customer_id = c.customer_id WHERE year(f.first_return) = 2025 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Average days between each customer's first and last order, by segment",
     "WITH span AS (SELECT customer_id, date_diff('day', MIN(order_date), MAX(order_date)) AS span_days FROM orders GROUP BY 1) SELECT c.segment, AVG(span.span_days) AS avg_span_days FROM customers c JOIN span ON span.customer_id = c.customer_id GROUP BY 1 ORDER BY 2 DESC"),
    (LAKE, "Average days from employee hire date to their first recorded shift, by department",
     "WITH f AS (SELECT employee_id, MIN(work_date) AS first_shift FROM attendance GROUP BY 1) SELECT d.department_name, AVG(date_diff('day', e.hire_date, f.first_shift)) AS avg_days FROM employees e JOIN departments d ON e.department_id = d.department_id JOIN f ON f.employee_id = e.employee_id GROUP BY 1 ORDER BY 2"),
    (LAKE, "Number of employees whose latest recorded shift was in June 2026, by department",
     "WITH l AS (SELECT employee_id, MAX(work_date) AS last_shift FROM attendance GROUP BY 1) SELECT d.department_name, COUNT(*) AS employees FROM employees e JOIN departments d ON e.department_id = d.department_id JOIN l ON l.employee_id = e.employee_id WHERE l.last_shift >= DATE '2026-06-01' AND l.last_shift < DATE '2026-07-01' GROUP BY 1 ORDER BY 2 DESC"),
    (LAKE, "Number of employees whose first shift over 9 hours happened in Q1 2026, by city",
     "WITH f AS (SELECT employee_id, MIN(work_date) AS first_long FROM attendance WHERE hours_worked > 9 GROUP BY 1) SELECT e.city, COUNT(*) AS employees FROM employees e JOIN f ON f.employee_id = e.employee_id WHERE f.first_long >= DATE '2026-01-01' AND f.first_long < DATE '2026-04-01' GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Average days from invoice issue date to first payment, by invoice year",
     "WITH f AS (SELECT invoice_id, MIN(paid_date) AS first_paid FROM payments GROUP BY 1) SELECT year(i.issue_date) AS issue_year, AVG(date_diff('day', i.issue_date, f.first_paid)) AS avg_days FROM invoices i JOIN f ON f.invoice_id = i.invoice_id GROUP BY 1 ORDER BY 1"),
    (WH, "Number of invoices whose first payment arrived within 15 days of the issue date, by customer",
     "WITH f AS (SELECT invoice_id, MIN(paid_date) AS first_paid FROM payments GROUP BY 1) SELECT i.customer, COUNT(*) AS fast_invoices FROM invoices i JOIN f ON f.invoice_id = i.invoice_id WHERE date_diff('day', i.issue_date, f.first_paid) <= 15 GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Number of accounts whose first Closed Won deal closed in 2025, by country",
     "WITH f AS (SELECT account_id, MIN(CAST(close_date AS DATE)) AS first_won FROM deals WHERE stage = 'Closed Won' GROUP BY 1) SELECT a.country, COUNT(*) AS accounts FROM accounts a JOIN f ON f.account_id = a.account_id WHERE year(f.first_won) = 2025 GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Average days between an account's first and last Closed Won deal, by country",
     "WITH span AS (SELECT account_id, date_diff('day', MIN(CAST(close_date AS DATE)), MAX(CAST(close_date AS DATE))) AS d FROM deals WHERE stage = 'Closed Won' GROUP BY 1 HAVING COUNT(*) >= 2) SELECT a.country, AVG(span.d) AS avg_span_days FROM accounts a JOIN span ON span.account_id = a.account_id GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "First and last visit date for each page from google traffic",
     "SELECT page, MIN(visit_date) AS first_visit, MAX(visit_date) AS last_visit FROM web_traffic WHERE source = 'google' GROUP BY 1 ORDER BY 1"),
    (S, "How many Enterprise and SMB buyers made their initial purchase within 45 days of account creation, by region?",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1) SELECT c.region, COUNT(*) AS buyers FROM customers c JOIN f ON f.customer_id = c.customer_id WHERE c.segment IN ('Enterprise', 'SMB') AND date_diff('day', c.signup_date, f.first_order) <= 45 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Median lag in days between registration date and initial purchase date, per customer segment",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1) SELECT c.segment, MEDIAN(date_diff('day', c.signup_date, f.first_order)) AS median_lag_days FROM customers c JOIN f ON f.customer_id = c.customer_id GROUP BY 1 ORDER BY 2"),
    (S, "Count of buyers whose initial completed purchase occurred in 2025, grouped by segment",
     "WITH f AS (SELECT customer_id, MIN(order_date) AS first_completed FROM orders WHERE status = 'completed' GROUP BY 1) SELECT c.segment, COUNT(*) AS buyers FROM customers c JOIN f ON f.customer_id = c.customer_id WHERE year(f.first_completed) = 2025 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Mean elapsed days from registration to initial Laptop purchase, by region",
     "WITH f AS (SELECT o.customer_id, MIN(o.order_date) AS first_laptop FROM orders o JOIN products p ON o.product_id = p.product_id WHERE p.category = 'Laptops' GROUP BY 1) SELECT c.region, AVG(date_diff('day', c.signup_date, f.first_laptop)) AS mean_days FROM customers c JOIN f ON f.customer_id = c.customer_id GROUP BY 1 ORDER BY 2"),
    (WH, "Count of clients whose earliest invoice was dated in the second half of 2025",
     "WITH f AS (SELECT customer, MIN(issue_date) AS first_inv FROM invoices GROUP BY 1) SELECT COUNT(*) AS clients FROM f WHERE first_inv >= DATE '2025-07-01' AND first_inv < DATE '2026-01-01'"),
    (WH, "Average wait in days between invoice creation and initial settlement, grouped by issue year",
     "WITH f AS (SELECT invoice_id, MIN(paid_date) AS first_paid FROM payments GROUP BY 1) SELECT year(i.issue_date) AS issue_year, AVG(date_diff('day', i.issue_date, f.first_paid)) AS avg_wait_days FROM invoices i JOIN f ON f.invoice_id = i.invoice_id GROUP BY 1 ORDER BY 1"),
    (LAKE, "Staff count whose initial overtime shift (over 9.5 hours) took place in May or June 2026, by department",
     "WITH f AS (SELECT employee_id, MIN(work_date) AS first_ot FROM attendance WHERE hours_worked > 9.5 GROUP BY 1) SELECT d.department_name, COUNT(*) AS staff FROM employees e JOIN departments d ON e.department_id = d.department_id JOIN f ON f.employee_id = e.employee_id WHERE f.first_ot >= DATE '2026-05-01' AND f.first_ot < DATE '2026-07-01' GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Count of organizations whose earliest Proposal deal closes in 2026, by industry",
     "WITH f AS (SELECT account_id, MIN(CAST(close_date AS DATE)) AS first_prop FROM deals WHERE stage = 'Proposal' GROUP BY 1) SELECT a.industry, COUNT(*) AS orgs FROM accounts a JOIN f ON f.account_id = a.account_id WHERE year(f.first_prop) = 2026 GROUP BY 1 ORDER BY 2 DESC"),
]

# ----------------------------------------------------------------------------- Group C: 1:N pre-aggregated joins & attribute carry-through
ONE_TO_MANY_CTE = [
    (WH, "Invoiced total, paid total, and net balance due by customer for 2025 invoices",
     "WITH inv AS (SELECT customer, SUM(amount) AS invoiced FROM invoices WHERE year(issue_date) = 2025 GROUP BY 1), pay AS (SELECT i.customer, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2025 GROUP BY 1) SELECT inv.customer, inv.invoiced, COALESCE(pay.paid, 0) AS paid, inv.invoiced - COALESCE(pay.paid, 0) AS balance_due FROM inv LEFT JOIN pay ON pay.customer = inv.customer ORDER BY 4 DESC"),
    (WH, "Invoiced amount, paid amount, and remaining balance by invoice month in 2025",
     "WITH inv AS (SELECT date_trunc('month', issue_date) AS month, SUM(amount) AS invoiced FROM invoices WHERE year(issue_date) = 2025 GROUP BY 1), pay AS (SELECT date_trunc('month', i.issue_date) AS month, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2025 GROUP BY 1) SELECT inv.month, inv.invoiced, COALESCE(pay.paid, 0) AS paid, inv.invoiced - COALESCE(pay.paid, 0) AS balance FROM inv LEFT JOIN pay ON pay.month = inv.month ORDER BY 1"),
    (WH, "Outstanding balance on invoices over 100,000 by customer",
     "WITH inv AS (SELECT customer, SUM(amount) AS invoiced FROM invoices WHERE amount > 100000 GROUP BY 1), pay AS (SELECT i.customer, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE i.amount > 100000 GROUP BY 1) SELECT inv.customer, inv.invoiced - COALESCE(pay.paid, 0) AS outstanding FROM inv LEFT JOIN pay ON pay.customer = inv.customer ORDER BY 2 DESC"),
    (LAKE, "Each department's annual budget next to its total monthly payroll",
     "WITH p AS (SELECT department_id, SUM(monthly_salary) AS payroll FROM employees GROUP BY 1) SELECT d.department_name, d.annual_budget, p.payroll FROM departments d JOIN p ON p.department_id = d.department_id ORDER BY 2 DESC"),
    (LAKE, "Each department's annual budget alongside its total overtime shift hours (shifts over 8 hours) in 2026",
     "WITH h AS (SELECT e.department_id, SUM(a.hours_worked) AS overtime_hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE year(a.work_date) = 2026 AND a.hours_worked > 8 GROUP BY 1) SELECT d.department_name, d.annual_budget, COALESCE(h.overtime_hours, 0) AS overtime_hours FROM departments d LEFT JOIN h ON h.department_id = d.department_id ORDER BY 1"),
    (LAKE, "Each department's annual budget and average shift length in 2026",
     "WITH h AS (SELECT e.department_id, AVG(a.hours_worked) AS avg_shift FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE year(a.work_date) = 2026 GROUP BY 1) SELECT d.department_name, d.annual_budget, h.avg_shift FROM departments d JOIN h ON h.department_id = d.department_id ORDER BY 1"),
    (LAKE, "Employee headcount and total shifts worked in 2026 by city",
     "WITH hc AS (SELECT city, COUNT(*) AS headcount FROM employees GROUP BY 1), sh AS (SELECT e.city, COUNT(*) AS shifts FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE year(a.work_date) = 2026 GROUP BY 1) SELECT hc.city, hc.headcount, COALESCE(sh.shifts, 0) AS shifts FROM hc LEFT JOIN sh ON sh.city = hc.city ORDER BY 1"),
    (S, "Each product's unit price alongside its total order revenue and order count",
     "WITH o AS (SELECT product_id, SUM(revenue) AS total_revenue, COUNT(*) AS order_count FROM orders GROUP BY 1) SELECT p.product_name, p.unit_price, COALESCE(o.total_revenue, 0) AS total_revenue, COALESCE(o.order_count, 0) AS order_count FROM products p LEFT JOIN o ON o.product_id = p.product_id ORDER BY 3 DESC"),
    (S, "Each product's unit price next to its total returned units",
     "WITH r AS (SELECT product_id, SUM(quantity) AS returned_units FROM orders WHERE status = 'returned' GROUP BY 1) SELECT p.product_name, p.unit_price, COALESCE(r.returned_units, 0) AS returned_units FROM products p LEFT JOIN r ON r.product_id = p.product_id ORDER BY 3 DESC"),
    (S, "Number of customers and total completed revenue by customer segment",
     "WITH c AS (SELECT segment, COUNT(*) AS customers FROM customers GROUP BY 1), r AS (SELECT c.segment, SUM(o.revenue) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY 1) SELECT c.segment, c.customers, COALESCE(r.revenue, 0) AS revenue FROM c LEFT JOIN r ON r.segment = c.segment ORDER BY 3 DESC"),
    (S, "Number of products and total units sold for each product category",
     "WITH p AS (SELECT category, COUNT(*) AS products FROM products GROUP BY 1), u AS (SELECT p.category, SUM(o.quantity) AS units FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY 1) SELECT p.category, p.products, COALESCE(u.units, 0) AS units FROM p LEFT JOIN u ON u.category = p.category ORDER BY 3 DESC"),
    (CRM, "Number of accounts, Closed Won total, and Closed Lost total for each industry",
     "WITH a AS (SELECT industry, COUNT(*) AS accounts FROM accounts GROUP BY 1), d AS (SELECT a.industry, SUM(CASE WHEN d.stage = 'Closed Won' THEN d.amount ELSE 0 END) AS won_total, SUM(CASE WHEN d.stage = 'Closed Lost' THEN d.amount ELSE 0 END) AS lost_total FROM deals d JOIN accounts a ON d.account_id = a.account_id GROUP BY 1) SELECT a.industry, a.accounts, COALESCE(d.won_total, 0) AS won_total, COALESCE(d.lost_total, 0) AS lost_total FROM a LEFT JOIN d ON d.industry = a.industry ORDER BY 3 DESC"),
    (CRM, "Each account's country and industry alongside its total deal count and won amount",
     "WITH d AS (SELECT account_id, COUNT(*) AS deal_count, SUM(CASE WHEN stage = 'Closed Won' THEN amount ELSE 0 END) AS won_amount FROM deals GROUP BY 1) SELECT a.account_id, a.name, a.country, a.industry, COALESCE(d.deal_count, 0) AS deal_count, COALESCE(d.won_amount, 0) AS won_amount FROM accounts a LEFT JOIN d ON d.account_id = a.account_id ORDER BY 6 DESC"),
    (LAKE, "Department annual budget paired with total monthly compensation and staff count",
     "WITH s AS (SELECT department_id, SUM(monthly_salary) AS monthly_comp, COUNT(*) AS staff FROM employees GROUP BY 1) SELECT d.department_name, d.annual_budget, s.monthly_comp, s.staff FROM departments d JOIN s ON s.department_id = d.department_id ORDER BY 2 DESC"),
    (LAKE, "City staff count paired with total overtime hours (shifts above 9 hours) in 2026",
     "WITH hc AS (SELECT city, COUNT(*) AS staff FROM employees GROUP BY 1), ot AS (SELECT e.city, SUM(a.hours_worked) AS ot_hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id WHERE year(a.work_date) = 2026 AND a.hours_worked > 9 GROUP BY 1) SELECT hc.city, hc.staff, COALESCE(ot.ot_hours, 0) AS ot_hours FROM hc LEFT JOIN ot ON ot.city = hc.city ORDER BY 3 DESC"),
    (S, "Item list price paired with total cancelled quantity and cancelled dollars",
     "WITH c AS (SELECT product_id, SUM(quantity) AS cancel_qty, SUM(revenue) AS cancel_rev FROM orders WHERE status = 'cancelled' GROUP BY 1) SELECT p.product_name, p.unit_price, COALESCE(c.cancel_qty, 0) AS cancel_qty, COALESCE(c.cancel_rev, 0) AS cancel_rev FROM products p LEFT JOIN c ON c.product_id = p.product_id ORDER BY 4 DESC"),
    (WH, "Client billing sum, payment count, and collection sum for invoices issued in 2026",
     "WITH inv AS (SELECT customer, SUM(amount) AS billed FROM invoices WHERE year(issue_date) = 2026 GROUP BY 1), pay AS (SELECT i.customer, COUNT(*) AS pay_count, SUM(p.amount) AS collected FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE year(i.issue_date) = 2026 GROUP BY 1) SELECT inv.customer, inv.billed, COALESCE(pay.pay_count, 0) AS pay_count, COALESCE(pay.collected, 0) AS collected FROM inv LEFT JOIN pay ON pay.customer = inv.customer ORDER BY 2 DESC"),
    (CRM, "Organization count and average open opportunity value per industry",
     "WITH a AS (SELECT industry, COUNT(*) AS orgs FROM accounts GROUP BY 1), d AS (SELECT a.industry, AVG(d.amount) AS avg_open FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage NOT IN ('Closed Won', 'Closed Lost') GROUP BY 1) SELECT a.industry, a.orgs, d.avg_open FROM a LEFT JOIN d ON d.industry = a.industry ORDER BY 3 DESC"),
]

# ----------------------------------------------------------------------------- Group D: date_diff directionality & filtered-denominator phrasings
DATE_DIFF_AND_RATES = [
    # Contrastive days early (actual -> due) vs days late (due -> actual)
    (WH, "Average days early for payments made on or before the due date, by invoice year",
     "SELECT year(i.issue_date) AS issue_year, AVG(date_diff('day', p.paid_date, i.due_date)) AS avg_days_early FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date <= i.due_date GROUP BY 1 ORDER BY 1"),
    (WH, "For invoices over 100,000 paid on or before the due date, how many days early were they paid on average, by customer?",
     "SELECT i.customer, AVG(date_diff('day', p.paid_date, i.due_date)) AS avg_days_early FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE i.amount > 100000 AND p.paid_date <= i.due_date GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Maximum number of days early a payment arrived before the due date, for each customer",
     "SELECT i.customer, MAX(date_diff('day', p.paid_date, i.due_date)) AS max_days_early FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date <= i.due_date GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "For invoices over 100,000 paid after the due date, how many days late were they on average, by customer?",
     "SELECT i.customer, AVG(date_diff('day', i.due_date, p.paid_date)) AS avg_days_late FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE i.amount > 100000 AND p.paid_date > i.due_date GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Average days remaining before 2026-12-31 for Closed Won deals closing in 2026, by owner",
     "SELECT owner, AVG(date_diff('day', CAST(close_date AS DATE), DATE '2026-12-31')) AS avg_days_before_yearend FROM deals WHERE stage = 'Closed Won' AND year(CAST(close_date AS DATE)) = 2026 GROUP BY 1 ORDER BY 2 DESC"),
    # Verb-phrased filtered denominators (numerator CASE WHEN strictly narrower than WHERE)
    (CRM, "Among deals that closed in 2025, what percentage were lost, by owner?",
     "SELECT owner, 100.0 * AVG(CASE WHEN stage = 'Closed Lost' THEN 1.0 ELSE 0.0 END) AS loss_pct FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') AND year(CAST(close_date AS DATE)) = 2025 GROUP BY 1 ORDER BY 1"),
    (CRM, "Among deals that closed in 2026, what percentage were won, by owner?",
     "SELECT owner, 100.0 * AVG(CASE WHEN stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS win_pct FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') AND year(CAST(close_date AS DATE)) = 2026 GROUP BY 1 ORDER BY 1"),
    (CRM, "Out of deals that have already closed (won or lost), what percentage were won in each country?",
     "SELECT a.country, 100.0 * AVG(CASE WHEN d.stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS win_pct FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage IN ('Closed Won', 'Closed Lost') GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Return rate by customer region, out of non-cancelled orders (completed or returned)",
     "SELECT c.region, 100.0 * AVG(CASE WHEN o.status = 'returned' THEN 1.0 ELSE 0.0 END) AS return_pct FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status IN ('completed', 'returned') GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Out of delivered orders (completed or returned), what share had a quantity of 4 or more, by segment?",
     "SELECT c.segment, AVG(CASE WHEN o.quantity >= 4 THEN 1.0 ELSE 0.0 END) AS share_qty4plus FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status IN ('completed', 'returned') GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Among orders placed in 2024, what percentage were cancelled, by product category?",
     "SELECT p.category, 100.0 * AVG(CASE WHEN o.status = 'cancelled' THEN 1.0 ELSE 0.0 END) AS cancel_pct FROM orders o JOIN products p ON o.product_id = p.product_id WHERE year(o.order_date) = 2024 GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Out of email and line tickets, what percentage got a CSAT score of 4 or 5, by priority?",
     "SELECT priority, 100.0 * AVG(CASE WHEN csat_score >= 4 THEN 1.0 ELSE 0.0 END) AS high_csat_pct FROM support_tickets WHERE channel IN ('email', 'line') GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Among high and urgent tickets, what share were resolved in under 10 hours, by channel?",
     "SELECT channel, AVG(CASE WHEN resolution_hours < 10 THEN 1.0 ELSE 0.0 END) AS fast_share FROM support_tickets WHERE priority IN ('high', 'urgent') GROUP BY 1 ORDER BY 2 DESC"),
    (LAKE, "Out of shifts longer than 7 hours, what percentage exceeded 9 hours, by department?",
     "SELECT d.department_name, 100.0 * AVG(CASE WHEN a.hours_worked > 9 THEN 1.0 ELSE 0.0 END) AS long_pct FROM attendance a JOIN employees e ON a.employee_id = e.employee_id JOIN departments d ON e.department_id = d.department_id WHERE a.hours_worked > 7 GROUP BY 1 ORDER BY 2 DESC"),
    (WH, "Mean lead time in days ahead of due date for early settlements (paid strictly before due_date), grouped by issue quarter",
     "SELECT date_trunc('quarter', i.issue_date) AS issue_quarter, AVG(date_diff('day', p.paid_date, i.due_date)) AS mean_days_ahead FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date < i.due_date GROUP BY 1 ORDER BY 1"),
    (WH, "How many days ahead of due_date did the earliest-settled payment arrive for each invoice year?",
     "SELECT year(i.issue_date) AS issue_year, MAX(date_diff('day', p.paid_date, i.due_date)) AS max_days_ahead FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id WHERE p.paid_date <= i.due_date GROUP BY 1 ORDER BY 1"),
    (CRM, "Among opportunities finalized in 2025 (won or lost), what fraction succeeded per country?",
     "SELECT a.country, AVG(CASE WHEN d.stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS win_fraction FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage IN ('Closed Won', 'Closed Lost') AND year(CAST(d.close_date AS DATE)) = 2025 GROUP BY 1 ORDER BY 2 DESC"),
    (CRM, "Out of finalized opportunities (won or lost) above 1,000,000, what percentage succeeded by owner?",
     "SELECT owner, 100.0 * AVG(CASE WHEN stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) AS big_win_pct FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') AND amount > 1000000 GROUP BY 1 ORDER BY 2 DESC"),
    (S, "Among fulfilled purchases (completed or returned) of Laptops or Phones, what fraction were returned by region?",
     "SELECT c.region, AVG(CASE WHEN o.status = 'returned' THEN 1.0 ELSE 0.0 END) AS return_fraction FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status IN ('completed', 'returned') AND p.category IN ('Laptops', 'Phones') GROUP BY 1 ORDER BY 2 DESC"),
    (UP, "Among chat and email requests, what proportion received a CSAT rating of 5, by priority?",
     "SELECT priority, AVG(CASE WHEN csat_score = 5 THEN 1.0 ELSE 0.0 END) AS top_csat_prop FROM support_tickets WHERE channel IN ('chat', 'email') GROUP BY 1 ORDER BY 2 DESC"),
]

# ----------------------------------------------------------------------------- Group E: simple top-N & weekday/weekend anchors
ANCHORS = [
    (UP, "Top 5 fastest resolved tickets with their channel and priority",
     "SELECT ticket_id, channel, priority, resolution_hours FROM support_tickets ORDER BY resolution_hours ASC LIMIT 5"),
    (UP, "Top 10 days with the highest sessions on /pricing",
     "SELECT visit_date, source, sessions FROM web_traffic WHERE page = '/pricing' ORDER BY sessions DESC LIMIT 10"),
    (S, "Top 5 largest single orders with customer name and product category",
     "SELECT o.order_id, c.customer_name, p.category, o.revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id ORDER BY o.revenue DESC LIMIT 5"),
    (CRM, "Top 5 largest open deals with their owner and stage",
     "SELECT deal_id, owner, stage, amount FROM deals WHERE stage NOT IN ('Closed Won', 'Closed Lost') ORDER BY amount DESC LIMIT 5"),
    (WH, "Top 5 largest unpaid invoices with customer and issue date",
     "SELECT i.invoice_id, i.customer, i.issue_date, i.amount FROM invoices i LEFT JOIN payments p ON p.invoice_id = i.invoice_id WHERE p.payment_id IS NULL ORDER BY i.amount DESC LIMIT 5"),
    (LAKE, "Top 5 longest individual shifts with employee name and city",
     "SELECT a.employee_id, e.full_name, e.city, a.work_date, a.hours_worked FROM attendance a JOIN employees e ON a.employee_id = e.employee_id ORDER BY a.hours_worked DESC LIMIT 5"),
    # Weekday vs weekend splits
    (S, "Total completed revenue on weekdays versus weekends by customer region",
     "SELECT c.region, CASE WHEN dayofweek(o.order_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, SUM(o.revenue) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY 1, 2 ORDER BY 1, 2"),
    (LAKE, "Total hours worked on weekdays versus weekends by department",
     "SELECT d.department_name, CASE WHEN dayofweek(a.work_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, SUM(a.hours_worked) AS hours FROM attendance a JOIN employees e ON a.employee_id = e.employee_id JOIN departments d ON e.department_id = d.department_id GROUP BY 1, 2 ORDER BY 1, 2"),
    (WH, "Total payment amount received on weekdays versus weekends by customer",
     "SELECT i.customer, CASE WHEN dayofweek(p.paid_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, SUM(p.amount) AS paid FROM payments p JOIN invoices i ON p.invoice_id = i.invoice_id GROUP BY 1, 2 ORDER BY 1, 2"),
    (CRM, "Total Closed Won deal amount on weekdays versus weekends by owner",
     "SELECT owner, CASE WHEN dayofweek(CAST(close_date AS DATE)) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, SUM(amount) AS won_amount FROM deals WHERE stage = 'Closed Won' GROUP BY 1, 2 ORDER BY 1, 2"),
    (UP, "Five quickest-resolved support requests showing ticket_id, channel, priority, and resolution_hours",
     "SELECT ticket_id, channel, priority, resolution_hours FROM support_tickets ORDER BY resolution_hours ASC LIMIT 5"),
    (LAKE, "Workday versus weekend shift counts grouped by employee city",
     "SELECT e.city, CASE WHEN dayofweek(a.work_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, COUNT(*) AS shifts FROM attendance a JOIN employees e ON a.employee_id = e.employee_id GROUP BY 1, 2 ORDER BY 1, 2"),
    (CRM, "Weekday versus weekend count of closed opportunities per industry",
     "SELECT a.industry, CASE WHEN dayofweek(CAST(d.close_date AS DATE)) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type, COUNT(*) AS closed_deals FROM deals d JOIN accounts a ON d.account_id = a.account_id WHERE d.stage IN ('Closed Won', 'Closed Lost') GROUP BY 1, 2 ORDER BY 1, 2"),
    (S, "Highest 8 orders by quantity showing order_id, customer_id, status, and revenue",
     "SELECT order_id, customer_id, status, quantity, revenue FROM orders ORDER BY quantity DESC, revenue DESC LIMIT 8"),
]


# ----------------------------------------------------------------------------- 6th repair class: ungrouped window aggregate
def corruptions_v4(sql: str):
    """Yield v2 corruptions plus ungrouped window-over-aggregate corruptions."""
    yield from v2.corruptions(sql)
    if "GROUP BY" in sql and "OVER (" in sql:
        # e.g. SUM(SUM(w.sessions)) OVER (...) -> SUM(w.sessions) OVER (...)
        broken = re.sub(r"\bSUM\((SUM|COUNT)\(([^)]+)\)\)\s+OVER\s*\(", r"SUM(\2) OVER (", sql, count=1)
        if broken != sql and "SUM(*)" not in broken:
            yield "ungrouped window aggregate", broken
        # e.g. LAG(SUM(o.revenue)) OVER (...) -> LAG(o.revenue) OVER (...)
        broken2 = re.sub(r"\bLAG\((SUM|AVG)\(([^)]+)\)\)\s+OVER\s*\(", r"LAG(\2) OVER (", sql, count=1)
        if broken2 != sql:
            yield "ungrouped window aggregate", broken2


def repair_examples_v4(own, dbs, schema):
    by_kind: dict[str, list] = {}
    for r in own:
        src, q, sql = r["_src"], r["_q"], r["messages"][-1]["content"]
        for kind, broken in corruptions_v4(sql):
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
    picked = []
    while len(picked) < N_REPAIR and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < N_REPAIR:
                picked.append(by_kind[kind].pop())
    return picked


def balanced_dim_window_pairs():
    """Sample a balanced subset of v3's dim_window_pairs (share, pct, rank) to avoid over-triggering SUM/OVER()."""
    all_pairs = v3.dim_window_pairs()
    buckets: dict[str, list] = {"share": [], "pct": [], "rank": []}
    for pair in all_pairs:
        q = pair[1].lower()
        if "rank " in q:
            buckets["rank"].append(pair)
        elif "percentage of the total" in q:
            buckets["pct"].append(pair)
        else:
            buckets["share"].append(pair)
    out = []
    per_bucket = max(1, N_DIM_WINDOW // 3)
    for key in ("share", "pct", "rank"):
        rng.shuffle(buckets[key])
        out.extend(buckets[key][:per_bucket])
    return out


# ----------------------------------------------------------------------------- leakage guard over all 133 test questions
def test_answers():
    ans = v3.test_answers()
    for h in HELDOUT3:
        db = DuckDBEngine(h["src"])
        for i, sql in enumerate(h.get("alts") or [h["ref"]]):
            df = db._con.sql(sql).pl()
            ans[h["q"] if i == 0 else f"{h['q']} #{i}"] = pl.read_csv(io.StringIO(df.write_csv()), infer_schema_length=0)
    return ans


def leaks(q, df, answers):
    qw = v1.words(q)
    for tq, _tdf in answers.items():
        tw = v1.words(tq.split(" #")[0])
        if qw and tw and len(qw & tw) / len(qw | tw) >= WORDING_OVERLAP:
            return f"wording ~ {tq!r}"
    return v1.leaks(q, df, answers)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    answers = test_answers()
    dbs, schema = {}, {}
    own, rejected = [], []

    win_time = v3.window_time_pairs()
    rng.shuffle(win_time)
    dim_win = balanced_dim_window_pairs()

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
        ("v4 ratio / weighted", RATIO_WEIGHTED),
        ("v4 first/last entity", FIRST_LAST_ENTITY),
        ("v4 1:N CTE", ONE_TO_MANY_CTE),
        ("v4 date_diff / rate", DATE_DIFF_AND_RATES),
        ("v4 anchors", ANCHORS),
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

    repairs = repair_examples_v4([r for r in own if r["_group"] != "top N per group"], dbs, schema)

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
