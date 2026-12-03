"""Third held-out set (written 2026-12-03, before the v4 training data): never trained on.

Same format and graders as ``hard_questions.HARD``. Written before ``build_train_v4.py`` so it stays a
strictly blind test set while ``hard``, ``heldout`` and ``heldout2`` act as the 70-question development
benchmark diagnosed after v3. Covers 6 capability dimensions (5 questions each, balanced across all 5 datasets):

- ratios of two measures & weighted averages (distinct from SUM/OVER() share-of-total)
- first / last event per entity CTEs (latency and entity counts)
- one-to-many pre-aggregated joins & parent attribute carry-through
- window functions over grouped time series & top-N per group
- filtered-denominator rates & conditional shares (varied verb/noun phrasings)
- date math, weekday/weekend splits & A-but-not-B anti-joins
"""

S, LAKE, WH, CRM, UP = (
    "data/sample",
    "data/test/lake",
    "data/test/warehouse.duckdb",
    "data/test/crm.sqlite",
    "data/test/upload_me",
)


def _ids_or_names(where_sql, id_col, name_col, table):
    """values_any alternatives for list questions: the answer may list ids or names."""
    return [f"SELECT {c} FROM {table} WHERE {where_sql}" for c in (id_col, name_col)]


HELDOUT3 = [
    # --- ratios of two measures & weighted averages ----------------------------------------------
    {
        "q": "Bounce rate weighted by sessions for each page",
        "src": UP,
        "check": "cols",
        "ref": "SELECT page, SUM(bounce_rate * sessions) / SUM(sessions) FROM web_traffic GROUP BY 1",
        "alt_scale": 100,
    },
    {
        "q": "Average realized price per unit sold (total revenue divided by total quantity) by product category",
        "src": S,
        "check": "cols",
        "ref": """SELECT p.category, SUM(o.revenue) / SUM(o.quantity)
                  FROM orders o JOIN products p USING (product_id) GROUP BY 1""",
    },
    {
        "q": "What fraction of each customer's total invoiced amount has been paid?",
        "src": WH,
        "check": "cols",
        "ref": """WITH inv AS (SELECT customer, SUM(amount) AS invoiced FROM invoices GROUP BY 1),
                       paid AS (SELECT i.customer, SUM(p.amount) AS paid
                                FROM payments p JOIN invoices i USING (invoice_id) GROUP BY 1)
                  SELECT inv.customer, COALESCE(paid.paid, 0) / inv.invoiced
                  FROM inv LEFT JOIN paid USING (customer)""",
        "alt_scale": 100,
    },
    {
        "q": "For each department, what percentage of its annual budget goes to yearly employee salaries?",
        "src": LAKE,
        "check": "cols",
        "ref": """WITH s AS (SELECT department_id, SUM(monthly_salary) * 12.0 AS yearly_sal
                             FROM employees GROUP BY 1)
                  SELECT d.department_name, s.yearly_sal / d.annual_budget
                  FROM departments d JOIN s USING (department_id)""",
        "alt_scale": 100,
    },
    {
        "q": "What share of total deal amount is Closed Won, by account country?",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT a.country, SUM(CASE WHEN d.stage = 'Closed Won' THEN d.amount ELSE 0 END) / SUM(d.amount)
                  FROM deals d JOIN accounts a USING (account_id) GROUP BY 1""",
        "alt_scale": 100,
    },
    # --- first / last event per entity CTEs ------------------------------------------------------
    {
        "q": "Average number of days from signup to most recent order, by customer region",
        "src": S,
        "check": "cols",
        "ref": """WITH l AS (SELECT customer_id, MAX(order_date) AS last_order FROM orders GROUP BY 1)
                  SELECT c.region, AVG(date_diff('day', c.signup_date, l.last_order))
                  FROM customers c JOIN l USING (customer_id) GROUP BY 1""",
    },
    {
        "q": "How many customers placed their first completed order in 2024, by region?",
        "src": S,
        "check": "cols",
        "ref": """WITH f AS (SELECT customer_id, MIN(order_date) AS first_order
                             FROM orders WHERE status = 'completed' GROUP BY 1)
                  SELECT c.region, COUNT(*) FROM customers c JOIN f USING (customer_id)
                  WHERE year(f.first_order) = 2024 GROUP BY 1""",
    },
    {
        "q": "Average days from invoice issue date to the latest payment date, per customer",
        "src": WH,
        "check": "cols",
        "ref": """WITH l AS (SELECT invoice_id, MAX(paid_date) AS last_paid FROM payments GROUP BY 1)
                  SELECT i.customer, AVG(date_diff('day', i.issue_date, l.last_paid))
                  FROM invoices i JOIN l USING (invoice_id) GROUP BY 1""",
    },
    {
        "q": "Number of employees whose first recorded shift was in January 2026, by city",
        "src": LAKE,
        "check": "cols",
        "ref": """WITH f AS (SELECT employee_id, MIN(work_date) AS first_shift FROM attendance GROUP BY 1)
                  SELECT e.city, COUNT(*) FROM employees e JOIN f USING (employee_id)
                  WHERE f.first_shift >= DATE '2026-01-01' AND f.first_shift < DATE '2026-02-01' GROUP BY 1""",
    },
    {
        "q": "Average span in days between an account's earliest and latest deal close date, by industry",
        "src": CRM,
        "check": "cols",
        "ref": """WITH span AS (SELECT account_id,
                                       date_diff('day', MIN(CAST(close_date AS DATE)), MAX(CAST(close_date AS DATE))) AS d
                                FROM deals GROUP BY 1)
                  SELECT a.industry, AVG(span.d) FROM accounts a JOIN span USING (account_id) GROUP BY 1""",
    },
    # --- 1:N pre-aggregated joins & parent attribute carry-through -------------------------------
    {
        "q": "Each department's annual budget alongside its employee headcount",
        "src": LAKE,
        "check": "cols",
        "ref": """WITH hc AS (SELECT department_id, COUNT(*) AS headcount FROM employees GROUP BY 1)
                  SELECT d.department_name, d.annual_budget, hc.headcount
                  FROM departments d JOIN hc USING (department_id)""",
    },
    {
        "q": "Each product's unit price next to its total completed units sold",
        "src": S,
        "check": "cols",
        "ref": """WITH u AS (SELECT product_id, SUM(quantity) AS units
                             FROM orders WHERE status = 'completed' GROUP BY 1)
                  SELECT p.product_name, p.unit_price, COALESCE(u.units, 0)
                  FROM products p LEFT JOIN u USING (product_id)""",
    },
    {
        "q": "Total invoiced amount and total paid amount by invoice issue quarter",
        "src": WH,
        "check": "cols",
        "ref": """WITH inv AS (SELECT date_trunc('quarter', issue_date) AS qtr, SUM(amount) AS invoiced
                               FROM invoices GROUP BY 1),
                       paid AS (SELECT date_trunc('quarter', i.issue_date) AS qtr, SUM(p.amount) AS paid
                                FROM payments p JOIN invoices i USING (invoice_id) GROUP BY 1)
                  SELECT inv.invoiced, COALESCE(paid.paid, 0)
                  FROM inv LEFT JOIN paid USING (qtr)""",
    },
    {
        "q": "Number of accounts and total open pipeline amount for each country",
        "src": CRM,
        "check": "cols",
        "ref": """WITH ac AS (SELECT country, COUNT(*) AS accounts FROM accounts GROUP BY 1),
                       op AS (SELECT a.country, SUM(d.amount) AS open_amt
                              FROM deals d JOIN accounts a USING (account_id)
                              WHERE d.stage NOT IN ('Closed Won', 'Closed Lost') GROUP BY 1)
                  SELECT ac.country, ac.accounts, COALESCE(op.open_amt, 0)
                  FROM ac LEFT JOIN op USING (country)""",
    },
    {
        "q": "Total monthly payroll and total hours worked in the first quarter of 2026, by city",
        "src": LAKE,
        "check": "cols",
        "ref": """WITH sal AS (SELECT city, SUM(monthly_salary) AS payroll FROM employees GROUP BY 1),
                       hrs AS (SELECT e.city, SUM(a.hours_worked) AS hours
                               FROM attendance a JOIN employees e USING (employee_id)
                               WHERE a.work_date >= DATE '2026-01-01' AND a.work_date < DATE '2026-04-01'
                               GROUP BY 1)
                  SELECT sal.city, sal.payroll, COALESCE(hrs.hours, 0)
                  FROM sal LEFT JOIN hrs USING (city)""",
    },
    # --- window functions over grouped time series & top-N per group -----------------------------
    {
        "q": "Running total of tickets opened by month for the email channel",
        "src": UP,
        "check": "cols",
        "ref": """SELECT SUM(COUNT(*)) OVER (ORDER BY date_trunc('month', opened_date))
                  FROM support_tickets WHERE channel = 'email'
                  GROUP BY date_trunc('month', opened_date)""",
    },
    {
        "q": "Running total of completed revenue by quarter in 2025",
        "src": S,
        "check": "cols",
        "ref": """SELECT SUM(SUM(revenue)) OVER (ORDER BY date_trunc('quarter', order_date))
                  FROM orders WHERE status = 'completed' AND year(order_date) = 2025
                  GROUP BY date_trunc('quarter', order_date)""",
    },
    {
        "q": "Month-over-month change in total sessions coming from google",
        "src": UP,
        "check": "values_any",
        "alts": [
            """WITH m AS (SELECT date_trunc('month', visit_date) AS mo, SUM(sessions) AS s
                          FROM web_traffic WHERE source = 'google' GROUP BY 1)
               SELECT s - LAG(s) OVER (ORDER BY mo) FROM m QUALIFY LAG(s) OVER (ORDER BY mo) IS NOT NULL""",
            """WITH m AS (SELECT date_trunc('month', visit_date) AS mo, SUM(sessions) AS s
                          FROM web_traffic WHERE source = 'google' GROUP BY 1)
               SELECT 100.0 * (s / LAG(s) OVER (ORDER BY mo) - 1) FROM m QUALIFY LAG(s) OVER (ORDER BY mo) IS NOT NULL""",
        ],
    },
    {
        "q": "The two highest-paid employees in each department",
        "src": LAKE,
        "check": "values_any",
        "alts": [
            f"""SELECT {c} FROM (
                  SELECT employee_id, full_name,
                         ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY monthly_salary DESC, employee_id ASC) AS rn
                  FROM employees) WHERE rn <= 2"""
            for c in ("employee_id", "full_name")
        ],
    },
    {
        "q": "The two largest deals by amount in each stage",
        "src": CRM,
        "check": "values_any",
        "alts": [
            """SELECT deal_id FROM (
                 SELECT deal_id,
                        ROW_NUMBER() OVER (PARTITION BY stage ORDER BY amount DESC, deal_id ASC) AS rn
                 FROM deals) WHERE rn <= 2""",
        ],
    },
    # --- filtered-denominator rates & conditional shares -----------------------------------------
    {
        "q": "Among deals that closed in 2026, what percentage were lost, by account industry?",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT a.industry, AVG(CASE WHEN d.stage = 'Closed Lost' THEN 1.0 ELSE 0.0 END)
                  FROM deals d JOIN accounts a USING (account_id)
                  WHERE d.stage IN ('Closed Won', 'Closed Lost') AND year(CAST(d.close_date AS DATE)) = 2026
                  GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Out of chat and phone tickets, what percentage were resolved within 12 hours, by priority?",
        "src": UP,
        "check": "cols",
        "ref": """SELECT priority, AVG(CASE WHEN resolution_hours <= 12 THEN 1.0 ELSE 0.0 END)
                  FROM support_tickets WHERE channel IN ('chat', 'phone') GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Among orders from Consumer customers, what share were completed, by product category?",
        "src": S,
        "check": "cols",
        "ref": """SELECT p.category, AVG(CASE WHEN o.status = 'completed' THEN 1.0 ELSE 0.0 END)
                  FROM orders o JOIN customers c USING (customer_id) JOIN products p USING (product_id)
                  WHERE c.segment = 'Consumer' GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Of the invoices issued in 2025, what percentage have been paid in full, by customer?",
        "src": WH,
        "check": "cols",
        "ref": """WITH per_inv AS (
                    SELECT i.invoice_id, i.customer, i.amount, COALESCE(SUM(p.amount), 0) AS paid
                    FROM invoices i LEFT JOIN payments p USING (invoice_id)
                    WHERE year(i.issue_date) = 2025
                    GROUP BY i.invoice_id, i.customer, i.amount)
                  SELECT customer, AVG(CASE WHEN paid >= amount - 0.005 THEN 1.0 ELSE 0.0 END)
                  FROM per_inv GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Among employees hired in 2023 or later, what share work in Bangkok, by department?",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT d.department_name, AVG(CASE WHEN e.city = 'Bangkok' THEN 1.0 ELSE 0.0 END)
                  FROM employees e JOIN departments d USING (department_id)
                  WHERE e.hire_date >= DATE '2023-01-01' GROUP BY 1""",
        "alt_scale": 100,
    },
    # --- date math, weekday/weekend splits & A-but-not-B anti-joins ------------------------------
    {
        "q": "Average days late for invoices issued in 2025 that were paid after their due date, by customer",
        "src": WH,
        "check": "cols",
        "ref": """SELECT i.customer, AVG(date_diff('day', i.due_date, p.paid_date))
                  FROM payments p JOIN invoices i USING (invoice_id)
                  WHERE year(i.issue_date) = 2025 AND p.paid_date > i.due_date GROUP BY 1""",
    },
    {
        "q": "Average CSAT score on weekdays versus weekends for each channel",
        "src": UP,
        "check": "cols",
        "ref": """SELECT channel, AVG(csat_score) FROM support_tickets
                  GROUP BY channel, dayofweek(opened_date) IN (0, 6)""",
    },
    {
        "q": "Average deal amount for deals closing on a Monday, by owner",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT owner, AVG(amount) FROM deals
                  WHERE dayofweek(CAST(close_date AS DATE)) = 1 GROUP BY 1""",
    },
    {
        "q": "Customers who bought Laptops in 2024 but never bought Monitors in 2024",
        "src": S,
        "check": "values_any",
        "alts": _ids_or_names(
            """customer_id IN (
                 SELECT o.customer_id FROM orders o JOIN products p USING (product_id)
                 WHERE p.category = 'Laptops' AND year(o.order_date) = 2024
                 EXCEPT
                 SELECT o.customer_id FROM orders o JOIN products p USING (product_id)
                 WHERE p.category = 'Monitors' AND year(o.order_date) = 2024)""",
            "customer_id", "customer_name", "customers"),
    },
    {
        "q": "Employees who worked a shift over 9 hours in March 2026 but none over 9 hours in April 2026",
        "src": LAKE,
        "check": "values_any",
        "alts": _ids_or_names(
            """employee_id IN (
                 SELECT employee_id FROM attendance
                 WHERE hours_worked > 9 AND work_date >= DATE '2026-03-01' AND work_date < DATE '2026-04-01'
                 EXCEPT
                 SELECT employee_id FROM attendance
                 WHERE hours_worked > 9 AND work_date >= DATE '2026-04-01' AND work_date < DATE '2026-05-01')""",
            "employee_id", "full_name", "employees"),
    },
]
