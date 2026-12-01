"""Held-out questions for judging fine-tunes: never trained on, written before any training on them.

Same format and graders as ``hard_questions.HARD`` (see that module for the ``check`` kinds). They cover
the four kinds of mistake Qwen3-4B makes on the hard set, on different tables and wording:
time periods, rates with a filtered denominator, "A but not B", and DuckDB date handling.

Time-period references return only the measure columns: the row count checks the grouping, and the
values check the numbers, so any date format in the answer is accepted.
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


HELDOUT = [
    # --- time periods ---------------------------------------------------------------------------
    {
        "q": "Weekly order count in the first quarter of 2025",
        "src": S,
        "check": "cols",
        "ref": """SELECT COUNT(*) FROM orders
                  WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2025-04-01'
                  GROUP BY date_trunc('week', order_date)""",
    },
    {
        "q": "Yearly completed revenue for each product category",
        "src": S,
        "check": "cols",
        "ref": """SELECT p.category, SUM(o.revenue) FROM orders o JOIN products p USING (product_id)
                  WHERE o.status = 'completed' GROUP BY p.category, year(o.order_date)""",
    },
    {
        "q": "Daily ticket count trend by channel",
        "src": UP,
        "check": "cols",
        "ref": "SELECT opened_date, channel, COUNT(*) FROM support_tickets GROUP BY 1, 2",
    },
    {
        "q": "Monthly total hours worked by department",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT d.department_name, SUM(a.hours_worked)
                  FROM attendance a JOIN employees e USING (employee_id) JOIN departments d USING (department_id)
                  GROUP BY d.department_name, date_trunc('month', a.work_date)""",
    },
    {
        "q": "Quarterly invoiced amount",
        "src": WH,
        "check": "cols",
        "ref": "SELECT SUM(amount) FROM invoices GROUP BY date_trunc('quarter', issue_date)",
    },
    {
        "q": "Number of deals closing in each month of 2026",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT COUNT(*) FROM deals WHERE year(CAST(close_date AS DATE)) = 2026
                  GROUP BY date_trunc('month', CAST(close_date AS DATE))""",
    },
    {
        "q": "Weekly average bounce rate for the /pricing page",
        "src": UP,
        "check": "cols",
        "ref": """SELECT AVG(bounce_rate) FROM web_traffic WHERE page = '/pricing'
                  GROUP BY date_trunc('week', visit_date)""",
    },
    {
        "q": "Cumulative number of completed orders by month in 2025",
        "src": S,
        "check": "cols",
        "ref": """SELECT SUM(COUNT(*)) OVER (ORDER BY date_trunc('month', order_date)) FROM orders
                  WHERE status = 'completed' AND year(order_date) = 2025
                  GROUP BY date_trunc('month', order_date)""",
    },
    {
        "q": "Month-over-month change in average hours per shift",
        "src": LAKE,
        "check": "values_any",
        "alts": [
            """SELECT AVG(hours_worked) - LAG(AVG(hours_worked)) OVER (ORDER BY date_trunc('month', work_date))
               FROM attendance GROUP BY date_trunc('month', work_date)""",
        ],
    },
    # --- rates and ratios -------------------------------------------------------------------------
    {
        "q": "Cancellation rate by customer region",
        "src": S,
        "check": "cols",
        "ref": """SELECT c.region, AVG(CASE WHEN o.status = 'cancelled' THEN 1.0 ELSE 0.0 END)
                  FROM orders o JOIN customers c USING (customer_id) GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "For each industry, what share of closed deals were won?",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT a.industry, AVG(CASE WHEN d.stage = 'Closed Won' THEN 1.0 ELSE 0.0 END)
                  FROM deals d JOIN accounts a USING (account_id)
                  WHERE d.stage IN ('Closed Won', 'Closed Lost') GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Percentage of high-priority tickets resolved within 8 hours, by channel",
        "src": UP,
        "check": "cols",
        "ref": """SELECT channel, AVG(CASE WHEN resolution_hours <= 8 THEN 1.0 ELSE 0.0 END)
                  FROM support_tickets WHERE priority = 'high' GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "What fraction of each city's employees were hired in 2024 or later?",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT city, AVG(CASE WHEN hire_date >= DATE '2024-01-01' THEN 1.0 ELSE 0.0 END)
                  FROM employees GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Percentage of payments that arrived after the invoice due date, by customer",
        "src": WH,
        "check": "cols",
        "ref": """SELECT i.customer, AVG(CASE WHEN p.paid_date > i.due_date THEN 1.0 ELSE 0.0 END)
                  FROM payments p JOIN invoices i USING (invoice_id) GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Each customer segment's share of total completed revenue",
        "src": S,
        "check": "cols",
        "ref": """SELECT c.segment, SUM(o.revenue) / SUM(SUM(o.revenue)) OVER ()
                  FROM orders o JOIN customers c USING (customer_id)
                  WHERE o.status = 'completed' GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Bounce rate weighted by sessions for each source",
        "src": UP,
        "check": "cols",
        "ref": "SELECT source, SUM(bounce_rate * sessions) / SUM(sessions) FROM web_traffic GROUP BY 1",
        "alt_scale": 100,
    },
    # --- A but not B ------------------------------------------------------------------------------
    {
        "q": "Accounts that have no Closed Won deals",
        "src": CRM,
        "check": "values_any",
        "alts": _ids_or_names(
            "NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = accounts.account_id AND d.stage = 'Closed Won')",
            "account_id", "name", "accounts"),
    },
    {
        "q": "Customers who ordered in the first quarter of 2025 but not in the second quarter",
        "src": S,
        "check": "values_any",
        "alts": _ids_or_names(
            """customer_id IN (SELECT customer_id FROM orders
                               WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2025-04-01'
                               EXCEPT SELECT customer_id FROM orders
                               WHERE order_date >= DATE '2025-04-01' AND order_date < DATE '2025-07-01')""",
            "customer_id", "customer_name", "customers"),
    },
    {
        "q": "Customers who have never returned an order",
        "src": S,
        "check": "values_any",
        "alts": _ids_or_names(
            "NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = customers.customer_id AND o.status = 'returned')",
            "customer_id", "customer_name", "customers"),
    },
    {
        "q": "Accounts that have lost deals but never won one",
        "src": CRM,
        "check": "values_any",
        "alts": _ids_or_names(
            """EXISTS (SELECT 1 FROM deals d WHERE d.account_id = accounts.account_id AND d.stage = 'Closed Lost')
               AND NOT EXISTS (SELECT 1 FROM deals d WHERE d.account_id = accounts.account_id AND d.stage = 'Closed Won')""",
            "account_id", "name", "accounts"),
    },
    {
        "q": "Employees who never worked a shift longer than 10 hours",
        "src": LAKE,
        "check": "values_any",
        "alts": _ids_or_names(
            "NOT EXISTS (SELECT 1 FROM attendance a WHERE a.employee_id = employees.employee_id AND a.hours_worked > 10)",
            "employee_id", "full_name", "employees"),
    },
    {
        "q": "Invoices that have been partly paid but not in full",
        "src": WH,
        "check": "values_any",
        "alts": [
            """SELECT i.invoice_id FROM invoices i JOIN payments p USING (invoice_id)
               GROUP BY i.invoice_id, i.amount HAVING SUM(p.amount) < i.amount""",
        ],
    },
    # --- DuckDB dates and dialect -----------------------------------------------------------------
    {
        "q": "Average number of days from signup to first order, by customer region",
        "src": S,
        "check": "cols",
        "ref": """WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1)
                  SELECT c.region, AVG(date_diff('day', c.signup_date, f.first_order))
                  FROM customers c JOIN f USING (customer_id) GROUP BY 1""",
    },
    {
        "q": "Average days late per customer, for payments made after the due date",
        "src": WH,
        "check": "cols",
        "ref": """SELECT i.customer, AVG(date_diff('day', i.due_date, p.paid_date))
                  FROM payments p JOIN invoices i USING (invoice_id)
                  WHERE p.paid_date > i.due_date GROUP BY 1""",
    },
    {
        "q": "Number of deals per stage with a close date in the first quarter of 2026",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT stage, COUNT(*) FROM deals
                  WHERE CAST(close_date AS DATE) BETWEEN DATE '2026-01-01' AND DATE '2026-03-31' GROUP BY 1""",
    },
    {
        "q": "Total deal amount by close year and owner",
        "src": CRM,
        "check": "cols",
        "ref": "SELECT owner, SUM(amount) FROM deals GROUP BY owner, year(CAST(close_date AS DATE))",
    },
    {
        "q": "How many employees were hired in each quarter of 2024?",
        "src": LAKE,
        "check": "cols",
        "ref": "SELECT COUNT(*) FROM employees WHERE year(hire_date) = 2024 GROUP BY quarter(hire_date)",
    },
    {
        "q": "Total sessions on weekends versus weekdays for each source",
        "src": UP,
        "check": "cols",
        "ref": """SELECT source, SUM(sessions) FROM web_traffic
                  GROUP BY source, dayofweek(visit_date) IN (0, 6)""",
    },
    {
        "q": "Open deals (not yet won or lost) with a close date before 2026-03-01",
        "src": CRM,
        "check": "values_any",
        "alts": [
            """SELECT deal_id FROM deals WHERE stage NOT IN ('Closed Won', 'Closed Lost')
               AND CAST(close_date AS DATE) < DATE '2026-03-01'""",
        ],
    },
    {
        "q": "Average resolution hours for tickets opened on Mondays, by priority",
        "src": UP,
        "check": "cols",
        "ref": """SELECT priority, AVG(resolution_hours) FROM support_tickets
                  WHERE dayofweek(opened_date) = 1 GROUP BY 1""",
    },
]
