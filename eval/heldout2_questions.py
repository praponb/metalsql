"""Second held-out set (written 2026-12-02, before the v3 training data): never trained on.

Same format and graders as ``hard_questions.HARD``. The first held-out set and the hard set leave only
8 failures for the app model, too few to tell a real gain from run-to-run noise, so these 30 add more
questions of the kinds it still gets wrong:

- window functions: running totals, ranks, period-over-period change, share of total
- rates whose denominator is filtered
- "A but not B"
- date differences and days of the week, including the text dates in the crm deals table
- double counting when a one-to-many join is summed (the "outstanding balance" trap)
- a few time-period questions on tables and wording the other sets don't use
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


HELDOUT2 = [
    # --- window functions -------------------------------------------------------------------------
    {
        "q": "Running total of payments received by month",
        "src": WH,
        "check": "cols",
        "ref": """SELECT SUM(SUM(amount)) OVER (ORDER BY date_trunc('month', paid_date)) FROM payments
                  GROUP BY date_trunc('month', paid_date)""",
    },
    {
        "q": "Cumulative headcount of hires by hire year",
        "src": LAKE,
        "check": "cols",
        "ref": "SELECT SUM(COUNT(*)) OVER (ORDER BY year(hire_date)) FROM employees GROUP BY year(hire_date)",
    },
    {
        "q": "Change in tickets opened compared with the previous month",
        "src": UP,
        "check": "values_any",
        "alts": [
            """SELECT COUNT(*) - LAG(COUNT(*)) OVER (ORDER BY date_trunc('month', opened_date))
               FROM support_tickets GROUP BY date_trunc('month', opened_date)""",
        ],
    },
    {
        "q": "The two best-selling products by completed revenue in each category",
        "src": S,
        "check": "values_any",
        "alts": [
            f"""SELECT {c} FROM (
                  SELECT p.product_id, p.product_name,
                         ROW_NUMBER() OVER (PARTITION BY p.category ORDER BY SUM(o.revenue) DESC) AS rn
                  FROM orders o JOIN products p USING (product_id) WHERE o.status = 'completed'
                  GROUP BY p.product_id, p.product_name, p.category) WHERE rn <= 2"""
            for c in ("product_id", "product_name")
        ],
    },
    {
        "q": "Each department's share of the company's total monthly payroll",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT d.department_name, SUM(e.monthly_salary) / SUM(SUM(e.monthly_salary)) OVER ()
                  FROM employees e JOIN departments d USING (department_id) GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Running total of sessions by week for the /signup page",
        "src": UP,
        "check": "cols",
        "ref": """SELECT SUM(SUM(sessions)) OVER (ORDER BY date_trunc('week', visit_date)) FROM web_traffic
                  WHERE page = '/signup' GROUP BY date_trunc('week', visit_date)""",
    },
    # --- rates with a filtered denominator -------------------------------------------------------
    {
        "q": "Among deals that closed in 2025, what percentage were won, by owner?",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT owner, AVG(CASE WHEN stage = 'Closed Won' THEN 1.0 ELSE 0.0 END) FROM deals
                  WHERE stage IN ('Closed Won', 'Closed Lost') AND year(CAST(close_date AS DATE)) = 2025
                  GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Percentage of urgent tickets that got a CSAT score of 4 or 5, by channel",
        "src": UP,
        "check": "cols",
        "ref": """SELECT channel, AVG(CASE WHEN csat_score >= 4 THEN 1.0 ELSE 0.0 END) FROM support_tickets
                  WHERE priority = 'urgent' GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Of the completed orders, what share had a quantity of 3 or more, by customer segment?",
        "src": S,
        "check": "cols",
        "ref": """SELECT c.segment, AVG(CASE WHEN o.quantity >= 3 THEN 1.0 ELSE 0.0 END)
                  FROM orders o JOIN customers c USING (customer_id) WHERE o.status = 'completed' GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "Return rate by product category, out of orders that were delivered (completed or returned)",
        "src": S,
        "check": "cols",
        "ref": """SELECT p.category, AVG(CASE WHEN o.status = 'returned' THEN 1.0 ELSE 0.0 END)
                  FROM orders o JOIN products p USING (product_id)
                  WHERE o.status IN ('completed', 'returned') GROUP BY 1""",
        "alt_scale": 100,
    },
    {
        "q": "In the Engineering department, what percentage of employees in each city earn over 150,000 a month?",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT e.city, AVG(CASE WHEN e.monthly_salary > 150000 THEN 1.0 ELSE 0.0 END)
                  FROM employees e JOIN departments d USING (department_id)
                  WHERE d.department_name = 'Engineering' GROUP BY 1""",
        "alt_scale": 100,
    },
    # --- A but not B ------------------------------------------------------------------------------
    {
        "q": "Customers who returned an order in 2024 but made no returns in 2025",
        "src": S,
        "check": "values_any",
        "alts": _ids_or_names(
            """customer_id IN (SELECT customer_id FROM orders WHERE status = 'returned' AND year(order_date) = 2024
                               EXCEPT SELECT customer_id FROM orders WHERE status = 'returned' AND year(order_date) = 2025)""",
            "customer_id", "customer_name", "customers"),
    },
    {
        "q": "Employees with a shift over 10 hours in January 2026 but no shift over 10 hours in February 2026",
        "src": LAKE,
        "check": "values_any",
        "alts": _ids_or_names(
            """employee_id IN (SELECT employee_id FROM attendance WHERE hours_worked > 10
                               AND work_date >= DATE '2026-01-01' AND work_date < DATE '2026-02-01'
                               EXCEPT SELECT employee_id FROM attendance WHERE hours_worked > 10
                               AND work_date >= DATE '2026-02-01' AND work_date < DATE '2026-03-01')""",
            "employee_id", "full_name", "employees"),
    },
    {
        "q": "Accounts in Thailand with no deal in the Proposal stage",
        "src": CRM,
        "check": "values_any",
        "alts": _ids_or_names(
            """country = 'Thailand' AND NOT EXISTS (SELECT 1 FROM deals d
                                                    WHERE d.account_id = accounts.account_id AND d.stage = 'Proposal')""",
            "account_id", "name", "accounts"),
    },
    {
        "q": "Customers who signed up in 2025 and have never had an order cancelled",
        "src": S,
        "check": "values_any",
        "alts": _ids_or_names(
            """year(signup_date) = 2025 AND NOT EXISTS (SELECT 1 FROM orders o
                                                       WHERE o.customer_id = customers.customer_id AND o.status = 'cancelled')""",
            "customer_id", "customer_name", "customers"),
    },
    {
        "q": "Customers with an invoice over 245,000 issued in 2025 but none over 245,000 issued in 2026",
        "src": WH,
        "check": "values_any",
        "alts": [
            """SELECT customer FROM invoices WHERE amount > 245000 AND year(issue_date) = 2025
               EXCEPT SELECT customer FROM invoices WHERE amount > 245000 AND year(issue_date) = 2026""",
        ],
    },
    # --- date differences, days of the week, text dates ------------------------------------------
    {
        "q": "Number of payments made more than 7 days after the invoice due date, per customer",
        "src": WH,
        "check": "cols",
        "ref": """SELECT i.customer, COUNT(*) FROM payments p JOIN invoices i USING (invoice_id)
                  WHERE date_diff('day', i.due_date, p.paid_date) > 7 GROUP BY 1""",
    },
    {
        "q": "Average hours worked on Fridays, by department",
        "src": LAKE,
        "check": "cols",
        "ref": """SELECT d.department_name, AVG(a.hours_worked)
                  FROM attendance a JOIN employees e USING (employee_id) JOIN departments d USING (department_id)
                  WHERE dayofweek(a.work_date) = 5 GROUP BY 1""",
    },
    {
        "q": "Total sessions on the /docs page for each day of the week",
        "src": UP,
        "check": "cols",
        "ref": "SELECT SUM(sessions) FROM web_traffic WHERE page = '/docs' GROUP BY dayofweek(visit_date)",
    },
    {
        "q": "Average deal amount for deals closing on a Friday, by stage",
        "src": CRM,
        "check": "cols",
        "ref": """SELECT stage, AVG(amount) FROM deals
                  WHERE dayofweek(CAST(close_date AS DATE)) = 5 GROUP BY 1""",
    },
    {
        "q": "For payments made on or before the due date, how many days early did they arrive on average, by customer?",
        "src": WH,
        "check": "cols",
        "ref": """SELECT i.customer, AVG(date_diff('day', p.paid_date, i.due_date))
                  FROM payments p JOIN invoices i USING (invoice_id) WHERE p.paid_date <= i.due_date GROUP BY 1""",
    },
    {
        "q": "How many days before or after 2026-06-30 does each Negotiation deal close?",
        "src": CRM,
        "check": "values_any",
        "alts": [
            "SELECT date_diff('day', DATE '2026-06-30', CAST(close_date AS DATE)) FROM deals WHERE stage = 'Negotiation'",
            "SELECT date_diff('day', CAST(close_date AS DATE), DATE '2026-06-30') FROM deals WHERE stage = 'Negotiation'",
        ],
    },
    {
        "q": "Number of customers who placed their first order within 60 days of signing up, by segment",
        "src": S,
        "check": "cols",
        "ref": """WITH f AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders GROUP BY 1)
                  SELECT c.segment, COUNT(*) FROM customers c JOIN f USING (customer_id)
                  WHERE date_diff('day', c.signup_date, f.first_order) <= 60 GROUP BY 1""",
    },
    # --- one-to-many joins that double count when summed -----------------------------------------
    {
        "q": "Total invoiced amount and total paid amount for each customer",
        "src": WH,
        "check": "cols",
        "ref": """WITH inv AS (SELECT customer, SUM(amount) AS invoiced FROM invoices GROUP BY 1),
                       paid AS (SELECT i.customer, SUM(p.amount) AS paid
                                FROM payments p JOIN invoices i USING (invoice_id) GROUP BY 1)
                  SELECT inv.customer, inv.invoiced, COALESCE(paid.paid, 0)
                  FROM inv LEFT JOIN paid USING (customer)""",
    },
    {
        "q": "Each department's annual budget next to its total hours worked in 2026",
        "src": LAKE,
        "check": "cols",
        "ref": """WITH h AS (SELECT e.department_id, SUM(a.hours_worked) AS hours
                             FROM attendance a JOIN employees e USING (employee_id)
                             WHERE year(a.work_date) = 2026 GROUP BY 1)
                  SELECT d.department_name, d.annual_budget, h.hours
                  FROM departments d JOIN h USING (department_id)""",
    },
    {
        "q": "Unpaid amount still owed on each invoice issued in 2026 that is not fully paid",
        "src": WH,
        "check": "values_any",
        "alts": [
            """SELECT i.amount - COALESCE(SUM(p.amount), 0) FROM invoices i LEFT JOIN payments p USING (invoice_id)
               WHERE year(i.issue_date) = 2026 GROUP BY i.invoice_id, i.amount
               HAVING i.amount - COALESCE(SUM(p.amount), 0) > 0.005""",
        ],
    },
    # --- time periods on new tables / wording ----------------------------------------------------
    {
        "q": "New customer signups per quarter by region",
        "src": S,
        "check": "cols",
        "ref": "SELECT region, COUNT(*) FROM customers GROUP BY region, date_trunc('quarter', signup_date)",
    },
    {
        "q": "Total amount paid each month in 2026",
        "src": WH,
        "check": "cols",
        "ref": """SELECT SUM(amount) FROM payments WHERE year(paid_date) = 2026
                  GROUP BY date_trunc('month', paid_date)""",
    },
    {
        "q": "Weekly sessions coming from line",
        "src": UP,
        "check": "cols",
        "ref": "SELECT SUM(sessions) FROM web_traffic WHERE source = 'line' GROUP BY date_trunc('week', visit_date)",
    },
    {
        "q": "Which owner closed the largest total Closed Won amount in 2026?",
        "src": CRM,
        "check": "top",
        "ref": """SELECT owner FROM deals WHERE stage = 'Closed Won' AND year(CAST(close_date AS DATE)) = 2026
                  GROUP BY owner ORDER BY SUM(amount) DESC LIMIT 1""",
    },
]
