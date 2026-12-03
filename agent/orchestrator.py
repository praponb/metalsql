"""Text-to-insight agent loop with self-healing SQL retries."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import polars as pl

import config
from agent import prompts
from engine.db import DuckDBEngine

logger = logging.getLogger(__name__)


class LLM(Protocol):
    """The subset of ``MLXInferenceEngine`` the agent relies on (lets tests inject a fake)."""

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = ...) -> str: ...

    def generate_sql(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = ...,
        *,
        temperature: float | None = ...,
    ) -> str: ...


def _normalize_sql(sql: str) -> str:
    return " ".join(sql.split()).lower()


# Time breakdowns a question can ask for, and the column-name stems that show a result has one.
_GRAIN_WORDS = {"daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter", "yearly": "year"}
_GRAIN_STEMS = {
    "day": ("day",),
    "week": ("week", "wk"),
    "month": ("month", "mon", "ym"),
    "quarter": ("quarter", "qtr"),
    "year": ("year", "yr"),
}
_GRAIN_EXAMPLE = {
    "day": "CAST(<date column> AS DATE) AS day",
    "week": "date_trunc('week', <date column>) AS week",
    "month": "date_trunc('month', <date column>) AS month",
    "quarter": "date_trunc('quarter', <date column>) AS quarter",
    "year": "year(<date column>) AS year",
}
_GRAIN_RE = re.compile(
    r"\b(?:(?P<adj>daily|weekly|monthly|quarterly|yearly)"
    r"|(?P<over>day|week|month|quarter|year)-over-(?P=over)"
    r"|(?:by|each|every)\s+(?:\w+\s+)?(?P<noun>day|week|month|quarter|year)s?)\b",
    re.IGNORECASE,
)
# Amounts that are defined per period: "monthly payroll" is a size, not a request for one row per month,
# when the data already stores them per that period (a "monthly_..." column).
_PERIODIC_AMOUNTS = {"payroll", "salary", "salaries", "wage", "wages", "pay", "budget", "budgets", "rent", "fee", "fees"}


def requested_time_grains(question: str, column_names: tuple[str, ...] = ()) -> list[str]:
    """Time breakdowns the question asks for: "monthly", "by close year", "in each quarter of 2024"...

    "In the first quarter of 2025" is a filter, not a breakdown, so it doesn't count. Neither does an
    adjective that is part of a column name: "average monthly salary" with a ``monthly_salary`` column,
    nor one in front of a per-period amount when a column holds amounts for that period: "total monthly
    payroll" with a ``monthly_salary`` column.
    """
    names = {c.lower() for c in column_names}
    grains: list[str] = []
    for m in _GRAIN_RE.finditer(question):
        if m["adj"]:
            following = re.match(r"\s+(\w+)", question[m.end() :])
            if following and f"{m['adj']}_{following[1]}".lower() in names:
                continue
            prefix = f"{m['adj'].lower()}_"
            if following and following[1].lower() in _PERIODIC_AMOUNTS and any(n.startswith(prefix) for n in names):
                continue
        grain = _GRAIN_WORDS[m["adj"].lower()] if m["adj"] else (m["over"] or m["noun"]).lower()
        if grain not in grains:
            grains.append(grain)
    return grains


def missing_time_grains(question: str, df: pl.DataFrame, column_names: tuple[str, ...] = ()) -> list[str]:
    """Requested time breakdowns that no result column provides.

    A date/time column satisfies any breakdown. Otherwise a non-decimal column must be named after the
    period ("month", "close_year"); a measure alias like "yearly_revenue" or "weekly_avg" doesn't count.
    """
    if any(dtype.is_temporal() for dtype in df.schema.values()):
        return []
    names = []
    for name, dtype in df.schema.items():
        if dtype.is_float():
            continue
        name = name.lower()
        for adjective in _GRAIN_WORDS:
            name = name.replace(adjective, "")
        names.append(name)
    return [
        g
        for g in requested_time_grains(question, column_names)
        if not any(stem in name for name in names for stem in (*_GRAIN_STEMS[g], "date", "period"))
    ]


def _time_grain_error(missing: list[str]) -> str:
    what = " and ".join(missing)
    examples = "; ".join(_GRAIN_EXAMPLE[g] for g in missing)
    return (
        f"The query ran, but the question asks for a breakdown by {what} and the result has no {what} column. "
        f"GROUP BY the {what} and include it in the SELECT, for example: {examples}."
    )


@dataclass
class Attempt:
    """One generate-and-execute round, kept as the agent's reflection history."""

    number: int
    sql: str
    success: bool
    error: str | None = None
    seconds: float = 0.0
    temperature: float | None = None


@dataclass
class AgentResult:
    question: str
    success: bool
    dataframe: pl.DataFrame | None = None
    sql: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    error: str | None = None
    summary: str | None = None
    truncated: bool = False


class SQLAgent:
    """Schema → prompt → SQL → guarded execution, retrying with DuckDB's error on failure."""

    def __init__(self, llm: LLM, db: DuckDBEngine, max_retries: int = config.MAX_RETRIES):
        self.llm = llm
        self.db = db
        self.max_retries = max_retries

    def run(self, question: str, summarize: bool = config.ENABLE_SUMMARY) -> AgentResult:
        result = AgentResult(question=question, success=False)
        system_prompt = prompts.sql_system_prompt(self.db.get_schema_context())
        user_prompt = prompts.sql_user_prompt(question)

        failed: dict[str, str] = {}  # normalised SQL -> its error, to catch repeats
        # First query that ran but missed a requested time breakdown; returned if no retry does better.
        fallback: tuple[str, pl.DataFrame, bool] | None = None

        # One initial attempt plus up to ``max_retries`` self-healing rounds.
        for number in range(1, self.max_retries + 2):
            started = time.perf_counter()
            try:
                sql, temperature = self._generate(system_prompt, user_prompt, question, number, failed)
            except Exception as exc:  # noqa: BLE001 - model failure is fatal, not retryable
                logger.exception("SQL generation failed")
                result.error = f"Model generation failed: {exc}"
                return result

            previous_error = failed.get(_normalize_sql(sql))
            if previous_error is not None:
                ok, df = False, None
                error = (
                    f"This query is identical to an earlier attempt that already failed with: {previous_error}\n"
                    "You must change the query to fix that error."
                )
            else:
                ok, df, error = self.db.execute_query(sql)
                if ok and df is not None and config.CHECK_TIME_GRAIN:
                    missing = missing_time_grains(question, df, self.db.column_names())
                    if missing:
                        if fallback is None:
                            fallback = (sql, df, self.db.last_result_truncated)
                        ok, error = False, _time_grain_error(missing)
            attempt = Attempt(number, sql, ok, error, time.perf_counter() - started, temperature)
            result.attempts.append(attempt)

            if ok:
                result.success = True
                result.sql = sql
                result.dataframe = df
                result.truncated = self.db.last_result_truncated
                break

            logger.info("Attempt %d failed: %s", number, error)
            error = error or "Unknown error"
            failed.setdefault(_normalize_sql(sql), error)
            user_prompt = prompts.remediation_prompt(question, sql, error)
        else:
            if fallback is not None:
                logger.info("No retry added the requested time breakdown; returning the first result")
                result.success = True
                result.sql, result.dataframe, result.truncated = fallback
            else:
                last = result.attempts[-1]
                result.sql = last.sql
                result.error = f"Could not produce a working query after {len(result.attempts)} attempts. Last error: {last.error}"
                return result

        if summarize and result.dataframe is not None:
            result.summary = self._summarize(result)
        return result

    def _generate(
        self,
        system_prompt: str,
        user_prompt: str,
        question: str,
        number: int,
        failed: dict[str, str],
    ) -> tuple[str, float | None]:
        """Generate SQL for attempt ``number``.

        Retries sample with rising temperature. If the model repeats a query that already
        failed, re-ask the original question listing only the errors, without the failed SQL.
        """
        sql, temperature = "", None
        for resample in range(config.MAX_DUPLICATE_RESAMPLES + 1):
            if number > 1:
                step = number - 2 + resample
                temperature = round(min(1.0, config.RETRY_TEMPERATURE + config.RETRY_TEMPERATURE_STEP * step), 2)
            if resample > 0:
                user_prompt = prompts.fresh_retry_prompt(question, list(dict.fromkeys(failed.values())))
            sql = self.llm.generate_sql(
                system_prompt,
                user_prompt,
                max_tokens=config.MAX_SQL_TOKENS,
                temperature=temperature,
            )
            if _normalize_sql(sql) not in failed:
                break
            logger.info("Attempt %d repeated a failed query (temperature=%s); re-sampling", number, temperature)
        return sql, temperature

    def _summarize(self, result: AgentResult) -> str | None:
        df = result.dataframe
        assert df is not None and result.sql is not None
        if df.is_empty():
            return "The query returned no rows."

        preview_rows = config.SUMMARY_PREVIEW_ROWS
        preview = df.head(preview_rows).write_csv()
        user_prompt = prompts.summary_user_prompt(result.question, result.sql, df.height, preview_rows, preview)
        try:
            return self.llm.generate(prompts.SUMMARY_SYSTEM_PROMPT, user_prompt, max_tokens=config.MAX_SUMMARY_TOKENS).strip()
        except Exception:  # noqa: BLE001 - summary is best-effort
            logger.exception("Summary generation failed")
            return None
