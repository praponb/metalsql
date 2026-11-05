import polars as pl
import pytest

from agent.orchestrator import SQLAgent
from engine.db import DuckDBEngine
from engine.sql_guard import extract_sql


class FakeLLM:
    """Replays canned completions and records the prompts it was given."""

    def __init__(self, sql_outputs, summary="Revenue is concentrated in EU."):
        self.sql_outputs = list(sql_outputs)
        self.summary = summary
        self.sql_prompts = []

    def generate(self, system_prompt, user_prompt, max_tokens=1024):
        return self.summary

    def generate_sql(self, system_prompt, user_prompt, max_tokens=1024):
        self.sql_prompts.append((system_prompt, user_prompt))
        return extract_sql(self.sql_outputs.pop(0))


@pytest.fixture
def db(tmp_path):
    pl.DataFrame({"region": ["EU", "US", "EU"], "amount": [10.0, 20.0, 5.0]}).write_parquet(tmp_path / "sales.parquet")
    return DuckDBEngine(str(tmp_path))


def test_success_first_try(db):
    llm = FakeLLM(["```sql\nSELECT region, sum(amount) AS total FROM sales GROUP BY region ORDER BY region\n```"])
    result = SQLAgent(llm, db).run("Revenue by region?")
    assert result.success and len(result.attempts) == 1
    assert result.dataframe.to_dicts() == [{"region": "EU", "total": 15.0}, {"region": "US", "total": 20.0}]
    assert result.summary == "Revenue is concentrated in EU."
    assert "sales" in llm.sql_prompts[0][0]  # schema is in the system prompt


def test_self_heals_with_error_feedback(db):
    llm = FakeLLM(
        [
            "SELECT regoin FROM sales",
            "DELETE FROM sales",
            "SELECT region FROM sales GROUP BY region ORDER BY region",
        ]
    )
    result = SQLAgent(llm, db).run("List regions", summarize=False)
    assert result.success and [a.success for a in result.attempts] == [False, False, True]

    retry_prompt = llm.sql_prompts[1][1]
    assert "Previous SQL:\nSELECT regoin FROM sales" in retry_prompt
    assert "regoin" in retry_prompt and "DuckDB Error:" in retry_prompt
    assert "read-only" in llm.sql_prompts[2][1]


def test_gives_up_after_max_retries(db):
    llm = FakeLLM(["SELECT nope FROM sales"] * 4)
    result = SQLAgent(llm, db, max_retries=3).run("?", summarize=False)
    assert not result.success
    assert len(result.attempts) == 4
    assert result.sql == "SELECT nope FROM sales"
    assert "after 4 attempts" in result.error
