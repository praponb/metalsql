"""MLXInferenceEngine's adapter handling, with mlx_lm.load faked so no weights are loaded."""

from __future__ import annotations

import pytest

import config

mlx_lm = pytest.importorskip("mlx_lm")

from engine.llm_mlx import MLXInferenceEngine  # noqa: E402


@pytest.fixture
def loads(monkeypatch):
    calls = []

    def fake_load(model_id, adapter_path=None, **kwargs):
        calls.append((model_id, adapter_path))
        return object(), object()

    monkeypatch.setattr(mlx_lm, "load", fake_load)
    monkeypatch.setattr(MLXInferenceEngine, "_apply_memory_limit", staticmethod(lambda: None))
    monkeypatch.setattr(MLXInferenceEngine, "_instances", {})
    return calls


def test_no_adapter_by_default(loads, monkeypatch):
    monkeypatch.setattr(config, "ADAPTER", "")
    llm = MLXInferenceEngine("some/model")
    assert loads == [("some/model", None)]
    assert llm.label == "some/model"


def test_adapter_from_config(loads, monkeypatch):
    monkeypatch.setattr(config, "ADAPTER", "/runs/v3/ckpt2")
    llm = MLXInferenceEngine("some/model")
    assert loads == [("some/model", "/runs/v3/ckpt2")]
    assert llm.label == "some/model + ckpt2"


def test_one_instance_per_model_and_adapter(loads, monkeypatch):
    monkeypatch.setattr(config, "ADAPTER", "")
    a = MLXInferenceEngine("some/model")
    assert MLXInferenceEngine("some/model") is a
    b = MLXInferenceEngine("some/model", adapter_path="/runs/v3/ckpt2")
    assert b is not a
    assert loads == [("some/model", None), ("some/model", "/runs/v3/ckpt2")]
