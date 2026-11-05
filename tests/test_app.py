from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSWORD", "s3cret")
    return AppTest.from_file(APP, default_timeout=30).run()


def test_password_gate_hides_app(app):
    assert not app.exception
    assert app.text_input[0].label == "Password"
    assert not app.chat_input
    assert not app.sidebar.button


def test_wrong_password_is_rejected(app):
    app.text_input[0].input("nope")
    app.button[0].click().run()
    assert "Wrong password." in [e.value for e in app.error]
    assert not app.chat_input


def test_right_password_unlocks(app):
    app.text_input[0].input("s3cret")
    app.button[0].click().run()
    assert not app.exception
    assert app.chat_input
    assert "Load path" in [b.label for b in app.sidebar.button]


def test_no_password_means_no_gate(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSWORD", "")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.chat_input
    assert "Password" not in [t.label for t in at.text_input]


class FakeEngine:
    """Stands in for MLXInferenceEngine so no model weights are needed."""

    def __init__(self, model_id=None):
        pass

    def generate(self, system_prompt, user_prompt, max_tokens=1024, *, temperature=None):
        return "Summary."

    def generate_sql(self, system_prompt, user_prompt, max_tokens=1024, *, temperature=None):
        return "SELECT status, count(*) AS n FROM orders GROUP BY status ORDER BY status"


@pytest.fixture
def app_with_orders(monkeypatch, tmp_path):
    import polars as pl
    import streamlit as st

    import engine.llm_mlx
    from engine.db import DuckDBEngine

    monkeypatch.setattr(config, "APP_PASSWORD", "")
    monkeypatch.setattr(engine.llm_mlx, "MLXInferenceEngine", FakeEngine)
    st.cache_resource.clear()

    pl.DataFrame({"order_id": [1, 2, 3], "status": ["completed", "returned", "completed"]}).write_parquet(
        tmp_path / "orders.parquet"
    )
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["db"] = DuckDBEngine(str(tmp_path))
    at.session_state["source_label"] = str(tmp_path)
    return at.run()


def _example_buttons(at, prefix):
    return [b for b in at.button if b.key and b.key.startswith(prefix)]


def test_example_buttons_shown_for_loaded_tables(app_with_orders):
    labels = [b.label for b in _example_buttons(app_with_orders, "example-main")]
    assert labels == ["Monthly completed revenue in 2025 by order_date", "Number of orders by status"]
    assert len(_example_buttons(app_with_orders, "example-side")) == 2


def test_clicking_example_asks_it(app_with_orders):
    at = app_with_orders
    next(b for b in _example_buttons(at, "example-main") if b.label == "Number of orders by status").click().run()
    assert not at.exception
    assert at.chat_message[0].markdown[0].value == "Number of orders by status"
    assert at.chat_message[1].dataframe[0].value.shape == (2, 2)
    assert not _example_buttons(at, "example-main")  # hidden once the chat has started
    assert len(_example_buttons(at, "example-side")) == 2  # still available in the sidebar
