from datetime import date

import polars as pl
import pytest

from agent.orchestrator import SQLAgent, missing_time_grains, requested_time_grains
from engine.db import DuckDBEngine
from engine.sql_guard import extract_sql


class FakeLLM:
    """Replays canned completions and records the prompts it was given."""

    def __init__(self, sql_outputs, summary="Revenue is concentrated in EU."):
        self.sql_outputs = list(sql_outputs)
        self.summary = summary
        self.sql_prompts = []
        self.calls = []

    def generate(self, system_prompt, user_prompt, max_tokens=1024):
        return self.summary

    def generate_sql(self, system_prompt, user_prompt, max_tokens=1024, *, temperature=None):
        self.sql_prompts.append((system_prompt, user_prompt))
        self.calls.append({"temperature": temperature})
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
    llm = FakeLLM([f"SELECT nope{i} FROM sales" for i in range(4)])
    result = SQLAgent(llm, db, max_retries=3).run("?", summarize=False)
    assert not result.success
    assert len(result.attempts) == 4
    assert result.sql == "SELECT nope3 FROM sales"
    assert "after 4 attempts" in result.error


def test_retries_sample_hotter(db):
    llm = FakeLLM(["SELECT regoin FROM sales", "SELECT region FROM sales GROUP BY region"])
    result = SQLAgent(llm, db).run("List regions", summarize=False)
    assert result.success
    assert [c["temperature"] for c in llm.calls] == [None, 0.4]
    assert [a.temperature for a in result.attempts] == [None, 0.4]


def test_resamples_when_model_repeats_failed_sql(db, monkeypatch):
    executed = []
    original = db.execute_query
    monkeypatch.setattr(db, "execute_query", lambda sql: executed.append(sql) or original(sql))

    bad = "SELECT regoin FROM sales"
    llm = FakeLLM([bad, bad, "select  REGOIN from sales", "SELECT region FROM sales GROUP BY region"])
    result = SQLAgent(llm, db).run("List regions", summarize=False)

    assert result.success and len(result.attempts) == 2  # repeats were re-sampled, not counted
    assert [c["temperature"] for c in llm.calls] == [None, 0.4, 0.6, 0.8]
    assert executed == [bad, "SELECT region FROM sales GROUP BY region"]

    # First retry uses the spec's remediation prompt; re-samples drop the failed SQL.
    assert "Previous SQL:" in llm.sql_prompts[1][1]
    for _, prompt in llm.sql_prompts[2:]:
        assert "Previous SQL:" not in prompt and "regoin" in prompt  # error kept, SQL dropped
        assert "List regions" in prompt


def test_repeat_after_resamples_is_not_executed(db, monkeypatch):
    executed = []
    original = db.execute_query
    monkeypatch.setattr(db, "execute_query", lambda sql: executed.append(sql) or original(sql))

    bad = "SELECT regoin FROM sales"
    llm = FakeLLM([bad] * 4 + ["SELECT region FROM sales GROUP BY region"])
    result = SQLAgent(llm, db).run("List regions", summarize=False)

    assert result.success and [a.success for a in result.attempts] == [False, False, True]
    assert "identical to an earlier attempt" in result.attempts[1].error
    assert "identical to an earlier attempt" in llm.sql_prompts[-1][1]
    assert executed == [bad, "SELECT region FROM sales GROUP BY region"]


@pytest.mark.parametrize(
    ("question", "grains"),
    [
        ("Monthly total hours worked by department", ["month"]),
        ("Total deal amount by close year and owner", ["year"]),
        ("How many employees were hired in each quarter of 2024?", ["quarter"]),
        ("Month-over-month change in completed revenue", ["month"]),
        ("Weekly order count in the first quarter of 2025", ["week"]),  # "first quarter" is a filter
        ("Revenue by region", []),
        ("Average days late per customer", []),
    ],
)
def test_requested_time_grains(question, grains):
    assert requested_time_grains(question) == grains


def test_grain_adjective_that_names_a_column_is_ignored():
    cols = ("monthly_salary", "hours_worked")
    assert requested_time_grains("Average monthly salary by department", cols) == []
    assert requested_time_grains("Monthly total hours worked by department", cols) == ["month"]


def test_grain_adjective_before_a_per_period_amount_is_ignored():
    cols = ("monthly_salary", "hours_worked")
    q = "Each department's share of the company's total monthly payroll"
    assert requested_time_grains(q, cols) == []
    assert requested_time_grains(q) == ["month"]  # no per-month column: may be a breakdown
    assert requested_time_grains("Monthly revenue by department", cols) == ["month"]
    assert requested_time_grains("Yearly payroll by department", cols) == ["year"]


def test_missing_time_grains():
    q = "Yearly revenue by category"
    assert missing_time_grains(q, pl.DataFrame({"category": ["a"], "yearly_revenue": [1.0]})) == ["year"]
    assert missing_time_grains(q, pl.DataFrame({"category": ["a"], "order_year": [2025], "rev": [1.0]})) == []
    assert missing_time_grains(q, pl.DataFrame({"category": ["a"], "y": [date(2025, 1, 1)], "rev": [1.0]})) == []


@pytest.fixture
def daily_db(tmp_path):
    pl.DataFrame(
        {"day": [date(2025, 1, 1), date(2025, 1, 1), date(2025, 1, 2)], "region": ["EU", "US", "EU"], "amount": [1.0, 2.0, 3.0]}
    ).write_parquet(tmp_path / "sales.parquet")
    return DuckDBEngine(str(tmp_path))


def test_retries_when_time_breakdown_is_missing(daily_db):
    llm = FakeLLM(
        [
            "SELECT region, sum(amount) AS daily_total FROM sales GROUP BY region",
            "SELECT day, region, sum(amount) AS total FROM sales GROUP BY day, region ORDER BY day, region",
        ]
    )
    result = SQLAgent(llm, daily_db).run("Daily total by region", summarize=False)
    assert result.success and [a.success for a in result.attempts] == [False, True]
    assert "breakdown by day" in result.attempts[0].error
    assert "breakdown by day" in llm.sql_prompts[1][1]
    assert result.dataframe.height == 3


def test_returns_first_result_when_no_retry_adds_the_breakdown(daily_db):
    first = "SELECT region, sum(amount) AS total FROM sales GROUP BY region ORDER BY region"
    llm = FakeLLM([first] + [f"SELECT region, count(*) AS n{i} FROM sales GROUP BY region" for i in range(3)])
    result = SQLAgent(llm, daily_db).run("Daily total by region", summarize=False)
    assert result.success and result.error is None
    assert len(result.attempts) == 4 and not any(a.success for a in result.attempts)
    assert result.sql == first and result.dataframe["total"].to_list() == [4.0, 2.0]


def test_time_check_can_be_turned_off(daily_db, monkeypatch):
    import config

    monkeypatch.setattr(config, "CHECK_TIME_GRAIN", False)
    llm = FakeLLM(["SELECT region, sum(amount) AS total FROM sales GROUP BY region"])
    result = SQLAgent(llm, daily_db).run("Daily total by region", summarize=False)
    assert result.success and len(result.attempts) == 1
