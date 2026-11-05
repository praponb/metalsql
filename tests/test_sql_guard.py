import pytest

from engine.sql_guard import SQLGuardError, extract_sql, validate_read_only


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("SELECT 1;", "SELECT 1"),
        ("```sql\nSELECT a FROM t\n```", "SELECT a FROM t"),
        ("<think>let me see\nSELECT nope</think>\n```sql\nSELECT 2\n```", "SELECT 2"),
        ("Here is the query:\nWITH x AS (SELECT 1) SELECT * FROM x;", "WITH x AS (SELECT 1) SELECT * FROM x"),
        ("```\nSELECT 3\n", "SELECT 3"),
        ("<think>unterminated reasoning SELECT", ""),
    ],
)
def test_extract_sql(raw, expected):
    assert extract_sql(raw) == expected


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM sales",
        "with t as (select 1 as a) select a from t",
        "(SELECT 1) UNION ALL (SELECT 2)",
        "SELECT 'DROP TABLE x; DELETE' AS s",
        'SELECT "update", "set" FROM t',
        "SELECT a -- delete everything\nFROM t",
        "SELECT * REPLACE (a + 1 AS a) FROM t",
        "SELECT 1;",
    ],
)
def test_allows_read_only(sql):
    assert validate_read_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE sales",
        "DELETE FROM sales",
        "INSERT INTO t VALUES (1)",
        "SELECT 1; DROP TABLE t",
        "WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d",
        "COPY (SELECT 1) TO 'out.csv'",
        "SELECT 1 FROM t; ATTACH 'x.db'",
        "PRAGMA database_list",
        "SELECT * FROM t WHERE x IN (SELECT 1) AND 1=1 /* ok */ ; INSTALL httpfs",
        "SET memory_limit='100GB'",
        "FROM t",
    ],
)
def test_rejects_unsafe(sql):
    with pytest.raises(SQLGuardError):
        validate_read_only(sql)
