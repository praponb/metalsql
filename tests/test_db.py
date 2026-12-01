import sqlite3

import polars as pl
import pytest

import config
from engine.db import DuckDBEngine


@pytest.fixture
def lake(tmp_path):
    pl.DataFrame({"id": [1, 2, 3, 4], "region": ["EU", "US", "EU", "APAC"], "amount": [10.0, 20.5, 7.25, 3.0]}).write_parquet(
        tmp_path / "sales.parquet"
    )
    (tmp_path / "Region Names.csv").write_text("code,name\nEU,Europe\nUS,United States\n")
    part = tmp_path / "events" / "year=2025"
    part.mkdir(parents=True)
    pl.DataFrame({"event": ["a", "b"]}).write_parquet(part / "0.parquet")

    con = sqlite3.connect(tmp_path / "crm.sqlite")
    con.execute("CREATE TABLE accounts (id INTEGER, owner TEXT)")
    con.executemany("INSERT INTO accounts VALUES (?, ?)", [(1, "ann"), (2, "bo")])
    con.commit()
    con.close()
    return tmp_path


def test_loads_directory(lake):
    db = DuckDBEngine(str(lake))
    assert set(db.list_tables()) == {'"sales"', '"region_names"', '"events"', '"accounts"'}

    ok, df, err = db.execute_query("SELECT region, sum(amount) AS total FROM sales GROUP BY region ORDER BY region")
    assert ok and err is None
    assert df.to_dicts()[0] == {"region": "APAC", "total": 3.0}

    ok, df, _ = db.execute_query("SELECT event, year FROM events ORDER BY event")
    assert ok and df["year"].to_list() == [2025, 2025]

    ok, df, _ = db.execute_query("SELECT owner FROM accounts ORDER BY id")
    assert ok and df["owner"].to_list() == ["ann", "bo"]


def test_schema_context_has_ddl_and_samples(lake):
    ctx = DuckDBEngine(str(lake)).get_schema_context()
    assert 'CREATE TABLE "sales"' in ctx
    assert '"amount" DOUBLE' in ctx
    assert "-- Sample rows:" in ctx and "EU" in ctx


def test_schema_context_caps_tables(tmp_path, monkeypatch):
    for i in range(5):
        pl.DataFrame({"x": [i]}).write_parquet(tmp_path / f"t{i}.parquet")
    monkeypatch.setattr(config, "MAX_SCHEMA_TABLES", 2)
    ctx = DuckDBEngine(str(tmp_path)).get_schema_context()
    assert ctx.count("CREATE TABLE") == 2
    assert "Only the first 2 tables" in ctx


def test_schema_context_lists_category_values(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_CATEGORY_VALUES", 3)
    pl.DataFrame(
        {
            "stage": ["Prospecting", "Closed Won", "Closed Lost", "Closed Won", "Prospecting"],
            "name": ["a", "b", "c", "d", "e"],  # 5 distinct values > limit of 3
            "note": ["x" * 50] * 5,  # too long to be a category
        }
    ).write_parquet(tmp_path / "deals.parquet")
    db = DuckDBEngine(str(tmp_path))
    ctx = db.get_schema_context()
    assert "-- Values of stage: 'Closed Lost', 'Closed Won', 'Prospecting'" in ctx
    assert "Values of name" not in ctx and "Values of note" not in ctx
    assert db.get_schema_context() == ctx  # cached values give the same context


def test_category_values_can_be_turned_off(lake, monkeypatch):
    monkeypatch.setattr(config, "MAX_CATEGORY_VALUES", 0)
    assert "-- Values of" not in DuckDBEngine(str(lake)).get_schema_context()


def test_schema_context_notes_dates_stored_as_text(tmp_path):
    con = sqlite3.connect(tmp_path / "crm.sqlite")
    con.execute("CREATE TABLE deals (id INTEGER, close_date TEXT, updated_at TEXT, code TEXT)")
    con.executemany(
        "INSERT INTO deals VALUES (?, ?, ?, ?)",
        [(i, f"2026-0{i}-15", f"2026-0{i}-15 10:3{i}:00", f"{2020 + i}") for i in range(1, 6)],
    )
    con.commit()
    con.close()
    ctx = DuckDBEngine(str(tmp_path)).get_schema_context()
    assert '-- close_date holds dates as text: use CAST("close_date" AS DATE)' in ctx
    assert '-- updated_at holds timestamps as text: use CAST("updated_at" AS TIMESTAMP)' in ctx
    assert "code holds" not in ctx  # years alone are not dates
    assert "Values of close_date" not in ctx  # a date column gets the hint, not a value list


def test_text_date_hint_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TEXT_DATE_HINT", False)
    pl.DataFrame({"d": ["2026-01-01", "2026-02-01"]}).write_parquet(tmp_path / "t.parquet")
    assert "as text" not in DuckDBEngine(str(tmp_path)).get_schema_context()


def test_rejects_mutation(lake):
    db = DuckDBEngine(str(lake))
    ok, df, err = db.execute_query("DROP VIEW sales")
    assert not ok and df is None and "read-only" in err
    assert '"sales"' in db.list_tables()


def test_reports_duckdb_errors(lake):
    ok, _, err = DuckDBEngine(str(lake)).execute_query("SELECT no_such_col FROM sales")
    assert not ok and "no_such_col" in err


def test_timeout_interrupts(monkeypatch):
    monkeypatch.setattr(config, "QUERY_TIMEOUT_SECONDS", 0.5)
    db = DuckDBEngine()
    ok, _, err = db.execute_query("SELECT sum(a.range * b.range) FROM range(1000000) a, range(1000000) b")
    assert not ok and "timed out" in err
    # Connection is still usable afterwards.
    assert db.execute_query("SELECT 42 AS x")[1].item() == 42


def test_result_row_cap(monkeypatch):
    monkeypatch.setattr(config, "MAX_RESULT_ROWS", 1000)
    db = DuckDBEngine()
    ok, df, _ = db.execute_query("SELECT range AS i FROM range(50000)")
    assert ok and df.height == 1000 and db.last_result_truncated


def test_duckdb_file_opened_read_only(tmp_path):
    import duckdb

    path = tmp_path / "w.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE t AS SELECT 1 AS a")
    con.close()

    db = DuckDBEngine(str(path))
    assert db.execute_query("SELECT a FROM t")[0]
    with pytest.raises(Exception):
        db._con.execute("CREATE TABLE u AS SELECT 1")
