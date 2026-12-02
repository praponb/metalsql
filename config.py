"""Central configuration: hardware budgets, model IDs and agent parameters.

Every value can be overridden with an environment variable of the same name
(prefixed with ``METALSQL_``), e.g. ``METALSQL_MAX_RETRIES=5``.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"METALSQL_{name}", default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(_env("DATA_DIR", str(PROJECT_ROOT / "data")))
UPLOAD_DIR = DATA_DIR / "uploads"

# --- LLM engine (MLX) ------------------------------------------------------
# 32 GB budget: ~6 GB OS, ~17.5 GB MLX (weights + 8K KV cache), 6 GB DuckDB, ~2.5 GB UI.
# The spec names "mlx-community/Qwen3-30B-A3B-Instruct-4bit", which does not exist on
# Hugging Face; the 2507 release is the published non-thinking Instruct checkpoint.
MODEL_ID = _env("MODEL_ID", "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit")
MLX_MEMORY_LIMIT_GB = _env_float("MLX_MEMORY_LIMIT_GB", 17.5)
# Optional LoRA adapter directory (adapters.safetensors + adapter_config.json) loaded on top of
# MODEL_ID without fusing. Empty: the base model only.
ADAPTER = _env("ADAPTER", "")
MAX_CONTEXT_TOKENS = _env_int("MAX_CONTEXT_TOKENS", 8192)
MAX_SQL_TOKENS = _env_int("MAX_SQL_TOKENS", 1024)
MAX_SUMMARY_TOKENS = _env_int("MAX_SUMMARY_TOKENS", 384)
TEMPERATURE = _env_float("TEMPERATURE", 0.0)

# --- DuckDB ----------------------------------------------------------------
DUCKDB_MEMORY_LIMIT = _env("DUCKDB_MEMORY_LIMIT", "6GB")
DUCKDB_THREADS = _env_int("DUCKDB_THREADS", 8)
QUERY_TIMEOUT_SECONDS = _env_float("QUERY_TIMEOUT_SECONDS", 30.0)
MAX_RESULT_ROWS = _env_int("MAX_RESULT_ROWS", 100_000)

# --- Schema introspection ----------------------------------------------------
MAX_SCHEMA_TABLES = _env_int("MAX_SCHEMA_TABLES", 25)
SAMPLE_ROWS = _env_int("SAMPLE_ROWS", 3)
SAMPLE_VALUE_MAX_CHARS = _env_int("SAMPLE_VALUE_MAX_CHARS", 40)
# Text columns with at most this many distinct values get all their values listed (0 turns it off).
MAX_CATEGORY_VALUES = _env_int("MAX_CATEGORY_VALUES", 12)
# Note text columns that hold dates, with the CAST to use (DuckDB has no parse_date/str_to_date).
TEXT_DATE_HINT = _env_bool("TEXT_DATE_HINT", True)
# Rows scanned per table to find category values and text dates.
CATEGORY_SCAN_ROWS = _env_int("CATEGORY_SCAN_ROWS", 200_000)
# Hard cap on the schema block so prompt + generation stays inside the 8K context.
MAX_SCHEMA_CHARS = _env_int("MAX_SCHEMA_CHARS", 18_000)

# --- Agent -----------------------------------------------------------------
MAX_RETRIES = _env_int("MAX_RETRIES", 3)
# Greedy decoding returns the same SQL every time, so retries sample with rising temperature.
RETRY_TEMPERATURE = _env_float("RETRY_TEMPERATURE", 0.4)
RETRY_TEMPERATURE_STEP = _env_float("RETRY_TEMPERATURE_STEP", 0.2)
# Extra samples per retry when the model repeats SQL that already failed.
MAX_DUPLICATE_RESAMPLES = _env_int("MAX_DUPLICATE_RESAMPLES", 2)
# Retry when a question asks for a time breakdown ("monthly", "by year") but the result has no such column.
CHECK_TIME_GRAIN = _env_bool("CHECK_TIME_GRAIN", True)
ENABLE_SUMMARY = _env_bool("ENABLE_SUMMARY", True)
SUMMARY_PREVIEW_ROWS = _env_int("SUMMARY_PREVIEW_ROWS", 20)

# --- UI --------------------------------------------------------------------
# When set, the app asks for this password first. Required when exposing the app beyond localhost.
APP_PASSWORD = _env("APP_PASSWORD", "")
