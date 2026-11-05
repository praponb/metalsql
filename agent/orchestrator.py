"""Text-to-insight agent loop with self-healing SQL retries."""

from __future__ import annotations

import logging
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

    def generate_sql(self, system_prompt: str, user_prompt: str, max_tokens: int = ...) -> str: ...


@dataclass
class Attempt:
    """One generate-and-execute round, kept as the agent's reflection history."""

    number: int
    sql: str
    success: bool
    error: str | None = None
    seconds: float = 0.0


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

        # One initial attempt plus up to ``max_retries`` self-healing rounds.
        for number in range(1, self.max_retries + 2):
            started = time.perf_counter()
            try:
                sql = self.llm.generate_sql(system_prompt, user_prompt, max_tokens=config.MAX_SQL_TOKENS)
            except Exception as exc:  # noqa: BLE001 - model failure is fatal, not retryable
                logger.exception("SQL generation failed")
                result.error = f"Model generation failed: {exc}"
                return result

            ok, df, error = self.db.execute_query(sql)
            attempt = Attempt(number, sql, ok, error, time.perf_counter() - started)
            result.attempts.append(attempt)

            if ok:
                result.success = True
                result.sql = sql
                result.dataframe = df
                result.truncated = self.db.last_result_truncated
                break

            logger.info("Attempt %d failed: %s", number, error)
            user_prompt = prompts.remediation_prompt(question, sql, error or "Unknown error")
        else:
            last = result.attempts[-1]
            result.sql = last.sql
            result.error = f"Could not produce a working query after {len(result.attempts)} attempts. Last error: {last.error}"
            return result

        if summarize and result.dataframe is not None:
            result.summary = self._summarize(result)
        return result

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
