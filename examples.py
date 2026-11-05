"""Clickable example questions, shown for whichever known tables are loaded.

Each entry lists the tables a group of questions needs; a group is offered only when all
of them are present. Every question here was checked against Qwen3-4B-Instruct-2507 on
the data from scripts/make_sample_data.py and scripts/make_test_data.py. With a small
model, naming the date column and the period ("by order_date", "per month") matters.
"""

from __future__ import annotations

EXAMPLES: list[tuple[tuple[str, ...], list[str]]] = [
    # data/sample (Load sample data)
    (
        ("orders",),
        [
            "Monthly completed revenue in 2025 by order_date",
            "Number of orders by status",
        ],
    ),
    (
        ("orders", "customers"),
        [
            "Total revenue by customer region, highest first",
            "Top 10 customers by total revenue",
            "Average order revenue by customer segment",
        ],
    ),
    (
        ("orders", "products"),
        [
            "Total revenue by product category, highest first",
            "Monthly revenue by product category using order_date",
        ],
    ),
    # data/test/lake
    (("employees",), ["Number of employees by city", "How many employees were hired each year in Bangkok?"]),
    (("employees", "departments"), ["Average monthly salary by department, highest first"]),
    (("attendance",), ["Total hours worked per month in 2026"]),
    (("attendance", "employees"), ["Average hours worked per day by city"]),
    # data/test/warehouse.duckdb
    (("invoices",), ["Total invoiced amount by customer", "Monthly invoiced amount by issue_date"]),
    (
        ("invoices", "payments"),
        [
            "Which invoices have no payment at all?",
            "Outstanding balance by customer: invoice amount minus payments",
        ],
    ),
    # data/test/crm.sqlite
    (("deals",), ["Total Closed Won deal amount by owner", "Number of deals by stage"]),
    (("deals", "accounts"), ["Number of deals by industry and stage", "Total Closed Won deal amount by account country"]),
    # data/test/upload_me
    (
        ("support_tickets",),
        [
            "How many tickets are there per channel?",
            "Average resolution hours by priority",
            "Average CSAT score by channel, highest first",
            "Number of tickets opened per month by opened_date",
            "Monthly average resolution hours by priority using opened_date",
            "Top 5 slowest tickets with their channel and priority",
            "Which priority has the most tickets resolved in under 4 hours?",
        ],
    ),
    (
        ("web_traffic",),
        [
            "Total sessions by page, highest first",
            "Total sessions by source",
            "Average bounce rate by page",
            "Daily total sessions by visit_date and source",
            "Weekly total sessions by visit_date using date_trunc",
            "Which source brings the most sessions to /pricing?",
        ],
    ),
]


def _bare_name(table: str) -> str:
    """'"main"."orders"' or '"orders"' -> 'orders'."""
    return table.rsplit(".", 1)[-1].strip('"').lower()


def examples_for(tables: list[str]) -> list[str]:
    """Example questions whose required tables are all loaded, in declaration order."""
    loaded = {_bare_name(t) for t in tables}
    questions: list[str] = []
    for required, group in EXAMPLES:
        if loaded.issuperset(required):
            questions.extend(q for q in group if q not in questions)
    return questions
