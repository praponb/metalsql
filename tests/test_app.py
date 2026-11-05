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
