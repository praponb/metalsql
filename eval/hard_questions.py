"""Untuned questions with hand-written reference SQL.

check = "cols": every reference column's values (rounded, as a multiset) must appear as some
         output column, and row counts must match (extra output columns are fine).
check = "top":  the first output row must contain the reference's first-row first value.
check = "values_any": some output column's non-null values equal one of the "alts" single-column results.
"""

HARD = [
    {
        "q": "Daily sessions trend by source",
        "src": "data/test/upload_me",
        "check": "cols",
        "ref": "SELECT visit_date, source, SUM(sessions) FROM web_traffic GROUP BY 1, 2",
    },
    {
        "q": "Order counts by customer region",
        "src": "data/sample",
        "check": "cols",
        "ref": "SELECT c.region, COUNT(*) FROM orders o JOIN customers c USING (customer_id) GROUP BY 1",
    },
    {
        "q": "Win rate by owner, counting only closed deals",
        "src": "data/test/crm.sqlite",
        "check": "cols",
        "ref": """SELECT owner, AVG(CASE WHEN stage = 'Closed Won' THEN 1.0 ELSE 0.0 END)
                  FROM deals WHERE stage IN ('Closed Won', 'Closed Lost') GROUP BY 1""",
        "alt_scale": 100,  # a percentage is also correct
    },
    {
        "q": "Month-over-month change in completed revenue during 2025",
        "src": "data/sample",
        "check": "values_any",
        "alts": [
            # absolute change, Feb..Nov 2025 (10 values); a NULL first row is allowed
            """WITH m AS (SELECT date_trunc('month', order_date) AS mo, SUM(revenue) AS rev FROM orders
               WHERE status = 'completed' AND year(order_date) = 2025 GROUP BY 1)
               SELECT rev - LAG(rev) OVER (ORDER BY mo) FROM m QUALIFY LAG(rev) OVER (ORDER BY mo) IS NOT NULL""",
            # percentage change
            """WITH m AS (SELECT date_trunc('month', order_date) AS mo, SUM(revenue) AS rev FROM orders
               WHERE status = 'completed' AND year(order_date) = 2025 GROUP BY 1)
               SELECT 100.0 * (rev / LAG(rev) OVER (ORDER BY mo) - 1) FROM m QUALIFY LAG(rev) OVER (ORDER BY mo) IS NOT NULL""",
        ],
    },
    {
        "q": "Average number of days between invoice issue date and payment date, per customer",
        "src": "data/test/warehouse.duckdb",
        "check": "cols",
        "ref": """SELECT i.customer, AVG(p.paid_date - i.issue_date) FROM invoices i
                  JOIN payments p USING (invoice_id) GROUP BY 1""",
    },
    {
        "q": "Which customers placed orders in 2024 but none in 2025?",
        "src": "data/sample",
        "check": "cols",
        "ref": """SELECT DISTINCT customer_id FROM orders WHERE year(order_date) = 2024
                  EXCEPT SELECT customer_id FROM orders WHERE year(order_date) = 2025""",
    },
    {
        "q": "Percentage of tickets resolved in under 24 hours for each priority",
        "src": "data/test/upload_me",
        "check": "cols",
        "ref": """SELECT priority, 100.0 * AVG(CASE WHEN resolution_hours < 24 THEN 1 ELSE 0 END)
                  FROM support_tickets GROUP BY 1""",
    },
    {
        "q": "Which department spends the largest share of its annual budget on salaries?",
        "src": "data/test/lake",
        "check": "top",
        "ref": """SELECT d.department_name FROM departments d JOIN employees e USING (department_id)
                  GROUP BY d.department_name, d.annual_budget
                  ORDER BY SUM(e.monthly_salary) * 12.0 / d.annual_budget DESC LIMIT 1""",
    },
    {
        "q": "Running total of Closed Won deal amount by close month",
        "src": "data/test/crm.sqlite",
        "check": "cols",
        "ref": """WITH m AS (SELECT date_trunc('month', CAST(close_date AS DATE)) AS mo, SUM(amount) AS amt
                  FROM deals WHERE stage = 'Closed Won' GROUP BY 1)
                  SELECT mo, SUM(amt) OVER (ORDER BY mo) FROM m""",
    },
    {
        "q": "Revenue lost to cancelled and returned orders by product category",
        "src": "data/sample",
        "check": "cols",
        "ref": """SELECT p.category, SUM(o.revenue) FROM orders o JOIN products p USING (product_id)
                  WHERE o.status IN ('cancelled', 'returned') GROUP BY 1""",
    },
]
