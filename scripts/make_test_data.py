"""Generate one small dataset per supported source type under data/test/ for trying the app.

    lake/              directory: CSV + Parquet + hive-partitioned Parquet (HR)
    warehouse.duckdb   DuckDB file, opened read-only (finance)
    crm.sqlite         SQLite file (sales CRM)
    upload_me/         single CSV and Parquet files for the Upload button

Usage:  python scripts/make_test_data.py
"""

from __future__ import annotations

import random
import shutil
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def _day(rng: random.Random, start: date, span_days: int) -> date:
    return start + timedelta(days=rng.randint(0, span_days))


def make_lake(out: Path, rng: random.Random) -> None:
    """HR data: a CSV, a Parquet file and a year=/month= partitioned Parquet folder."""
    departments = pl.DataFrame(
        {
            "department_id": [1, 2, 3, 4, 5],
            "department_name": ["Engineering", "Sales", "Finance", "Marketing", "Support"],
            "annual_budget": [4_200_000, 2_500_000, 900_000, 1_400_000, 800_000],
        }
    )
    departments.write_parquet(out / "departments.parquet")

    cities = ["Bangkok", "Chiang Mai", "Singapore", "Tokyo"]
    employees = pl.DataFrame(
        {
            "employee_id": list(range(1, 121)),
            "full_name": [f"Employee {i:03d}" for i in range(1, 121)],
            "department_id": [rng.choice([1, 1, 1, 2, 2, 3, 4, 5]) for _ in range(120)],
            "city": [rng.choice(cities) for _ in range(120)],
            "hire_date": [_day(rng, date(2019, 1, 1), 2400) for _ in range(120)],
            "monthly_salary": [rng.randrange(35_000, 180_000, 500) for _ in range(120)],
        }
    )
    employees.write_csv(out / "employees.csv")

    for month in range(1, 7):
        rows = []
        for emp in range(1, 121):
            for day in range(1, 29, 3):
                rows.append((emp, date(2026, month, day), round(rng.uniform(6.0, 10.5), 1)))
        part = out / "attendance" / "year=2026" / f"month={month}"
        part.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema=["employee_id", "work_date", "hours_worked"], orient="row").write_parquet(
            part / "data.parquet"
        )


def make_warehouse(path: Path, rng: random.Random) -> None:
    """Finance data in a DuckDB file: invoices and (partial) payments."""
    invoices, payments = [], []
    customers = ["Acme Co", "Siam Retail", "Blue Ocean Ltd", "Northwind", "Lotus Foods", "Kanto Labs"]
    for inv in range(1, 401):
        issued = _day(rng, date(2025, 1, 1), 640)
        amount = round(rng.uniform(5_000, 250_000), 2)
        invoices.append((inv, rng.choice(customers), issued, issued + timedelta(days=30), amount, "THB"))
        roll = rng.random()
        if roll < 0.75:  # paid in full, sometimes late
            payments.append((len(payments) + 1, inv, issued + timedelta(days=rng.randint(5, 50)), amount))
        elif roll < 0.9:  # partially paid
            payments.append((len(payments) + 1, inv, issued + timedelta(days=rng.randint(5, 40)), round(amount / 2, 2)))

    con = duckdb.connect(str(path))
    try:
        inv_df = pl.DataFrame(
            invoices,
            schema=["invoice_id", "customer", "issue_date", "due_date", "amount", "currency"],
            orient="row",
        )
        pay_df = pl.DataFrame(payments, schema=["payment_id", "invoice_id", "paid_date", "amount"], orient="row")
        con.execute("CREATE TABLE invoices AS SELECT * FROM inv_df")
        con.execute("CREATE TABLE payments AS SELECT * FROM pay_df")
    finally:
        con.close()


def make_crm(path: Path, rng: random.Random) -> None:
    """Sales CRM data in a SQLite file: accounts and deals."""
    industries = ["Retail", "Manufacturing", "Healthcare", "Fintech", "Logistics"]
    countries = ["Thailand", "Vietnam", "Singapore", "Japan", "Indonesia"]
    stages = ["Prospecting", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]
    owners = ["Ploy", "Nat", "Ken", "Mai"]

    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, name TEXT, industry TEXT, country TEXT)")
        con.execute(
            "CREATE TABLE deals (deal_id INTEGER PRIMARY KEY, account_id INTEGER, stage TEXT, "
            "amount REAL, close_date TEXT, owner TEXT)"
        )
        con.executemany(
            "INSERT INTO accounts VALUES (?, ?, ?, ?)",
            [(i, f"Account {i:02d}", rng.choice(industries), rng.choice(countries)) for i in range(1, 61)],
        )
        con.executemany(
            "INSERT INTO deals VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    i,
                    rng.randint(1, 60),
                    rng.choice(stages),
                    round(rng.uniform(50_000, 3_000_000), 2),
                    _day(rng, date(2025, 6, 1), 500).isoformat(),
                    rng.choice(owners),
                )
                for i in range(1, 301)
            ],
        )
        con.commit()
    finally:
        con.close()


def make_uploads(out: Path, rng: random.Random) -> None:
    """Standalone files to try with the Upload button."""
    channels = ["email", "chat", "phone", "line"]
    priorities = ["low", "medium", "high", "urgent"]
    tickets = []
    for t in range(1, 501):
        opened = _day(rng, date(2026, 1, 1), 300)
        hours = round(rng.expovariate(1 / 18), 1)
        tickets.append((t, rng.choice(channels), rng.choice(priorities), opened, hours, rng.randint(1, 5)))
    pl.DataFrame(
        tickets,
        schema=["ticket_id", "channel", "priority", "opened_date", "resolution_hours", "csat_score"],
        orient="row",
    ).write_csv(out / "support_tickets.csv")

    pages = ["/", "/pricing", "/docs", "/blog", "/signup"]
    sources = ["google", "direct", "facebook", "line", "newsletter"]
    traffic = [
        (date(2026, 1, 1) + timedelta(days=d), page, src, rng.randint(20, 900), round(rng.uniform(0.2, 0.8), 2))
        for d in range(0, 180)
        for page in pages
        for src in rng.sample(sources, 2)
    ]
    pl.DataFrame(traffic, schema=["visit_date", "page", "source", "sessions", "bounce_rate"], orient="row").write_parquet(
        out / "web_traffic.parquet"
    )


def main(seed: int = 11) -> Path:
    rng = random.Random(seed)
    root = config.DATA_DIR / "test"
    if root.exists():
        shutil.rmtree(root)
    for sub in ("lake", "upload_me"):
        (root / sub).mkdir(parents=True)

    make_lake(root / "lake", rng)
    make_warehouse(root / "warehouse.duckdb", rng)
    make_crm(root / "crm.sqlite", rng)
    make_uploads(root / "upload_me", rng)
    print(f"Wrote test data to {root}")
    return root


if __name__ == "__main__":
    main()
