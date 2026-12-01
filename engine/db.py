"""DuckDB data store: source loading, schema introspection and sandboxed read-only execution."""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from pathlib import Path

import duckdb
import polars as pl
import pyarrow as pa

import config
from engine.sql_guard import SQLGuardError, validate_read_only

logger = logging.getLogger(__name__)

PARQUET_SUFFIXES = {".parquet", ".pq"}
CSV_SUFFIXES = {".csv", ".tsv", ".txt"}
SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}
DUCKDB_SUFFIXES = {".duckdb", ".ddb"}

_SYSTEM_SCHEMAS = ("information_schema", "pg_catalog")


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _table_name_from(path: Path) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", path.stem).strip("_").lower() or "table"
    return f"t_{name}" if name[0].isdigit() else name


def _is_sqlite(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


class DuckDBEngine:
    """Owns one DuckDB connection with hardware limits and a read-only query sandbox.

    ``db_path`` may be ``":memory:"``, a ``.duckdb`` file (opened read-only), a single
    Parquet / CSV / SQLite file, or a directory of such files. In a directory, each
    top-level file becomes a table and each sub-directory of Parquet files becomes one
    (hive-partitioned) table.
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.last_result_truncated = False
        # (schema, table) -> notes on its text columns; scanning is costly, so it's done once per table.
        self._value_cache: dict[tuple[str, str], list[str]] = {}

        path = Path(db_path).expanduser() if db_path != ":memory:" else None
        if path is not None and path.is_file() and path.suffix.lower() in DUCKDB_SUFFIXES:
            self._con = duckdb.connect(str(path), read_only=True)
        else:
            self._con = duckdb.connect(":memory:")

        self._con.execute(f"SET memory_limit = {_quote_literal(config.DUCKDB_MEMORY_LIMIT)}")
        self._con.execute(f"SET threads = {int(config.DUCKDB_THREADS)}")
        # Never let a query silently pull extensions from the network.
        self._con.execute("SET autoinstall_known_extensions = false")

        if path is not None and not (path.is_file() and path.suffix.lower() in DUCKDB_SUFFIXES):
            self.load_path(path)

    # ------------------------------------------------------------------ loading
    def load_path(self, path: str | Path) -> list[str]:
        """Register a file or directory as table(s). Returns the created table names."""
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Data source not found: {path}")
        self._value_cache.clear()
        if path.is_dir():
            return self._load_directory(path)
        return self.register_file(path)

    def register_file(self, path: str | Path, table_name: str | None = None) -> list[str]:
        """Expose a Parquet/CSV file as a view, or copy a SQLite file's tables. Returns table names."""
        path = Path(path).expanduser().resolve()
        self._value_cache.clear()
        suffix = path.suffix.lower()
        name = table_name or self._unique_name(_table_name_from(path))

        if suffix in PARQUET_SUFFIXES:
            self._create_view(name, f"read_parquet({_quote_literal(str(path))})")
        elif suffix in CSV_SUFFIXES:
            self._create_view(name, f"read_csv_auto({_quote_literal(str(path))})")
        elif suffix in SQLITE_SUFFIXES or _is_sqlite(path):
            return self._load_sqlite(path)
        else:
            raise ValueError(f"Unsupported file type: {path.name}")
        return [name]

    def _load_directory(self, directory: Path) -> list[str]:
        created: list[str] = []
        for entry in sorted(directory.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if any(p.suffix.lower() in PARQUET_SUFFIXES for p in entry.rglob("*")):
                    name = self._unique_name(_table_name_from(entry))
                    glob = _quote_literal(str(entry / "**" / "*.parquet"))
                    self._create_view(name, f"read_parquet({glob}, hive_partitioning = true)")
                    created.append(name)
            elif entry.suffix.lower() in PARQUET_SUFFIXES | CSV_SUFFIXES | SQLITE_SUFFIXES:
                created.extend(self.register_file(entry))
        if not created:
            logger.warning("No supported data files found in %s", directory)
        return created

    def _load_sqlite(self, path: Path) -> list[str]:
        """Copy every SQLite table into DuckDB (avoids needing the networked sqlite extension)."""
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        created: list[str] = []
        try:
            tables = [
                row[0]
                for row in src.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            for table in tables:
                df = pl.read_database(f"SELECT * FROM {_quote_ident(table)}", src)
                name = self._unique_name(_table_name_from(Path(table)))
                self._con.register("__metalsql_import", df.to_arrow())
                try:
                    self._con.execute(f"CREATE OR REPLACE TABLE {_quote_ident(name)} AS SELECT * FROM __metalsql_import")
                finally:
                    self._con.unregister("__metalsql_import")
                created.append(name)
        finally:
            src.close()
        return created

    def _create_view(self, name: str, source_sql: str) -> None:
        self._con.execute(f"CREATE OR REPLACE VIEW {_quote_ident(name)} AS SELECT * FROM {source_sql}")

    def _unique_name(self, base: str) -> str:
        existing = {t.lower() for _, t in self._list_tables()}
        name, i = base, 2
        while name.lower() in existing:
            name, i = f"{base}_{i}", i + 1
        return name

    # ------------------------------------------------------------- introspection
    def _list_tables(self, limit: int | None = None) -> list[tuple[str, str]]:
        sql = (
            "SELECT table_schema, table_name FROM information_schema.tables "
            f"WHERE table_schema NOT IN {_SYSTEM_SCHEMAS!r} "
            "ORDER BY table_schema = 'main' DESC, table_schema, table_name"
        )
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return [(s, t) for s, t in self._con.execute(sql).fetchall()]

    def list_tables(self) -> list[str]:
        """Qualified names of all user tables/views (main schema unqualified)."""
        return [self._qualified(s, t) for s, t in self._list_tables()]

    @staticmethod
    def _qualified(schema: str, table: str) -> str:
        return _quote_ident(table) if schema == "main" else f"{_quote_ident(schema)}.{_quote_ident(table)}"

    def column_names(self) -> tuple[str, ...]:
        """Names of every column in every user table."""
        rows = self._con.execute(
            f"SELECT DISTINCT column_name FROM information_schema.columns WHERE table_schema NOT IN {_SYSTEM_SCHEMAS!r}"
        ).fetchall()
        return tuple(r[0] for r in rows)

    def get_schema_context(self) -> str:
        """Returns formatted schema + column types + sample values for all tables."""
        blocks: list[str] = []
        total = 0
        tables = self._list_tables(limit=config.MAX_SCHEMA_TABLES)
        for schema, table in tables:
            block = self._describe_table(schema, table)
            if total + len(block) > config.MAX_SCHEMA_CHARS:
                blocks.append("-- (schema truncated: further tables omitted to fit the context window)")
                break
            blocks.append(block)
            total += len(block)

        if not blocks:
            return "-- No tables are loaded."
        if len(self._list_tables()) > len(tables):
            blocks.append(f"-- Only the first {config.MAX_SCHEMA_TABLES} tables are shown.")
        return "\n\n".join(blocks)

    def _describe_table(self, schema: str, table: str) -> str:
        qualified = self._qualified(schema, table)
        columns = self._con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
            [schema, table],
        ).fetchall()
        col_lines = ",\n".join(f"  {_quote_ident(c)} {t}" for c, t in columns)
        ddl = f"CREATE TABLE {qualified} (\n{col_lines}\n);"

        try:
            rows = self._con.execute(f"SELECT * FROM {qualified} LIMIT {int(config.SAMPLE_ROWS)}").fetchall()
        except duckdb.Error as exc:  # e.g. a view over a file that has since moved
            return f"{ddl}\n-- Sample rows unavailable: {exc}"

        if not rows:
            return f"{ddl}\n-- (table is empty)"

        header = " | ".join(c for c, _ in columns)
        sample_lines = [f"-- {header}"] + [f"-- {' | '.join(self._fmt_value(v) for v in row)}" for row in rows]
        value_lines = self._text_column_notes(schema, table, columns)
        return f"{ddl}\n-- Sample rows:\n" + "\n".join(sample_lines + value_lines)

    def _text_column_notes(self, schema: str, table: str, columns: list[tuple[str, str]]) -> list[str]:
        """Schema notes on text columns that a small model can't infer from 3 sample rows.

        - Every value of a short text column with few distinct values, e.g. a deal stage: the model
          can't guess literals like 'Closed Won'.
        - Text columns that hold dates (common in SQLite and CSV): the model otherwise reaches for
          parse_date / str_to_date, which DuckDB doesn't have.

        Only the first ``CATEGORY_SCAN_ROWS`` rows are scanned, to bound the cost on large files.
        """
        limit = config.MAX_CATEGORY_VALUES
        text_cols = [c for c, t in columns if t.upper() == "VARCHAR"]
        if not text_cols or (limit <= 0 and not config.TEXT_DATE_HINT):
            return []
        key = (schema, table)
        if key in self._value_cache:
            return self._value_cache[key]

        source = (
            f"(SELECT {', '.join(_quote_ident(c) for c in text_cols)} "
            f"FROM {self._qualified(schema, table)} LIMIT {int(config.CATEGORY_SCAN_ROWS)})"
        )
        stats = []
        for c in text_cols:
            q = _quote_ident(c)
            stats += [f"approx_count_distinct({q})", f"count({q})", f"count(CASE WHEN length({q}) <= 10 THEN TRY_CAST({q} AS DATE) END)", f"count(TRY_CAST({q} AS TIMESTAMP))"]
        lines: list[str] = []
        try:
            row = self._con.execute(f"SELECT {', '.join(stats)} FROM {source}").fetchone() or ()
            for i, col in enumerate(text_cols):
                estimate, non_null, as_date, as_timestamp = row[4 * i : 4 * i + 4]
                if config.TEXT_DATE_HINT and non_null and as_timestamp == non_null:
                    kind = "DATE" if as_date == non_null else "TIMESTAMP"
                    q = _quote_ident(col)
                    lines.append(
                        f"-- {col} holds {kind.lower()}s as text: use CAST({q} AS {kind}) before date functions "
                        f"(DuckDB has no parse_date, str_to_date or to_date)"
                    )
                    continue
                # approx_count_distinct can be off by a few percent, so allow some slack before the exact count.
                if limit <= 0 or not estimate or estimate > limit * 2:
                    continue
                values = [
                    v
                    for (v,) in self._con.execute(
                        f"SELECT DISTINCT {_quote_ident(col)} FROM {source} "
                        f"WHERE {_quote_ident(col)} IS NOT NULL ORDER BY 1 LIMIT {limit + 1}"
                    ).fetchall()
                ]
                if not values or len(values) > limit or any(len(v) > config.SAMPLE_VALUE_MAX_CHARS for v in values):
                    continue
                lines.append(f"-- Values of {col}: {', '.join(_quote_literal(v) for v in values)}")
        except duckdb.Error as exc:
            logger.warning("Could not describe text columns of %s.%s: %s", schema, table, exc)
            return []
        self._value_cache[key] = lines
        return lines

    @staticmethod
    def _fmt_value(value: object) -> str:
        if value is None:
            return "NULL"
        text = str(value).replace("\n", " ")
        limit = config.SAMPLE_VALUE_MAX_CHARS
        return text if len(text) <= limit else text[: limit - 1] + "…"

    # ----------------------------------------------------------------- execution
    def execute_query(self, sql: str) -> tuple[bool, pl.DataFrame | None, str | None]:
        """Returns (is_success, dataframe, error_message)."""
        self.last_result_truncated = False
        try:
            safe_sql = validate_read_only(sql)
        except SQLGuardError as exc:
            return False, None, f"Rejected by read-only guard: {exc}"

        cursor = self._con.cursor()
        outcome: dict[str, object] = {}

        def run() -> None:
            try:
                relation = cursor.sql(safe_sql)
                # DuckDB >= 2.0 renamed fetch_arrow_reader to to_arrow_reader.
                if hasattr(relation, "to_arrow_reader"):
                    reader = relation.to_arrow_reader(batch_size=10_000)
                else:
                    reader = relation.fetch_arrow_reader(batch_size=10_000)
                batches, rows = [], 0
                for batch in reader:
                    batches.append(batch)
                    rows += batch.num_rows
                    if rows > config.MAX_RESULT_ROWS:
                        outcome["truncated"] = True
                        break
                table = pa.Table.from_batches(batches, schema=reader.schema)
                outcome["df"] = pl.from_arrow(table).head(config.MAX_RESULT_ROWS)
            except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the self-healing loop
                outcome["error"] = f"{type(exc).__name__}: {exc}"

        worker = threading.Thread(target=run, name="duckdb-query", daemon=True)
        worker.start()
        worker.join(config.QUERY_TIMEOUT_SECONDS)

        if worker.is_alive():
            cursor.interrupt()
            worker.join(5)
            cursor.close()
            return False, None, (
                f"Query timed out after {config.QUERY_TIMEOUT_SECONDS:.0f}s and was cancelled. "
                "Avoid Cartesian joins, add join conditions or filters, and aggregate earlier."
            )

        cursor.close()
        if "error" in outcome:
            return False, None, str(outcome["error"])
        self.last_result_truncated = bool(outcome.get("truncated"))
        return True, outcome["df"], None  # type: ignore[return-value]

    def close(self) -> None:
        self._con.close()
