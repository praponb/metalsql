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
