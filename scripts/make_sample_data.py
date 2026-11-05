"""Generate a small synthetic retail dataset under data/sample/ for trying the agent.

Usage:  python scripts/make_sample_data.py
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
import random

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def main(seed: int = 7) -> Path:
    rng = random.Random(seed)
    out = config.DATA_DIR / "sample"
    out.mkdir(parents=True, exist_ok=True)

    regions = ["North America", "Europe", "APAC", "LATAM"]
    customers = pl.DataFrame(
        {
            "customer_id": list(range(1, 501)),
            "customer_name": [f"Customer {i:03d}" for i in range(1, 501)],
            "region": [rng.choice(regions) for _ in range(500)],
            "segment": [rng.choice(["Consumer", "SMB", "Enterprise"]) for _ in range(500)],
            "signup_date": [date(2023, 1, 1) + timedelta(days=rng.randint(0, 900)) for _ in range(500)],
        }
    )

    categories = {"Laptops": 1200, "Monitors": 300, "Accessories": 40, "Phones": 800, "Audio": 150}
    product_rows = []
    for pid in range(1, 61):
        cat = rng.choice(list(categories))
        product_rows.append((pid, f"{cat[:-1]} Model {pid}", cat, round(categories[cat] * rng.uniform(0.6, 1.6), 2)))
    products = pl.DataFrame(product_rows, schema=["product_id", "product_name", "category", "unit_price"], orient="row")

    prices = dict(zip(products["product_id"], products["unit_price"]))
    orders = []
    start = date(2024, 1, 1)
    for oid in range(1, 20_001):
        pid = rng.randint(1, 60)
        qty = rng.choices([1, 2, 3, 4, 5], weights=[60, 20, 10, 6, 4])[0]
        orders.append(
            (
                oid,
                rng.randint(1, 500),
                pid,
                start + timedelta(days=rng.randint(0, 670)),
                qty,
                round(prices[pid] * qty * rng.choice([1.0, 1.0, 0.9, 0.85]), 2),
                rng.choices(["completed", "returned", "cancelled"], weights=[90, 6, 4])[0],
            )
        )
    order_df = pl.DataFrame(
        orders,
        schema=["order_id", "customer_id", "product_id", "order_date", "quantity", "revenue", "status"],
        orient="row",
    )

    customers.write_parquet(out / "customers.parquet")
    products.write_parquet(out / "products.parquet")
    order_df.write_parquet(out / "orders.parquet")
    print(f"Wrote sample data to {out}")
    return out


if __name__ == "__main__":
    main()
