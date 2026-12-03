# MetalSQL: a local, privacy-first data and BI agent

MetalSQL is a Text-to-SQL analytics agent that runs entirely on an Apple Silicon Mac. You ask a question in plain English. Qwen3-30B-A3B (4-bit, served by [MLX LM](https://github.com/ml-explore/mlx-lm)) writes DuckDB SQL against your local Parquet, CSV, SQLite or DuckDB data. The agent runs the query in a read-only sandbox and repairs it if it fails. Results appear in a Streamlit app as a table, a Plotly chart and a short executive summary.

Nothing leaves the machine. Once the model is downloaded, the app runs fully offline.

## Architecture

```
Question ─▶ app.py (Streamlit)
              └─▶ agent/orchestrator.py  SQLAgent.run()
                    1. engine/db.py        get_schema_context()   DDL + 3 sample rows + text-column notes, ≤25 tables
                    2. agent/prompts.py    system + user prompt
                    3. engine/llm_mlx.py   generate_sql()         strips <think>, extracts SQL from fences
                    4. engine/sql_guard.py validate_read_only()   single SELECT/WITH, keyword blacklist
                    5. engine/db.py        execute_query()        30 s timeout, 6 GB cap, row cap
                         ├─ ok    → time-breakdown check → Polars DataFrame → chart + executive summary
                         └─ error → remediation prompt (SQL + DuckDB error) → retry (max 3)
```

Retries sample at rising temperature (0.4, then 0.6, and so on), because greedy decoding returns the same SQL every time. Small models often copy the "Previous SQL" verbatim instead of fixing it. When a retry repeats a query that already failed, the agent re-asks the original question with only the list of earlier errors and leaves out the failed SQL. It tries this up to `MAX_DUPLICATE_RESAMPLES` times before spending the attempt.

The schema lists every value of each short text column with at most `MAX_CATEGORY_VALUES` (12) distinct values, for example `-- Values of stage: 'Closed Lost', 'Closed Won', ...`. Sample rows rarely show them all, and a model can't guess literals like `'Closed Won'`. Text columns that hold dates (common in SQLite and CSV files) get a note such as `-- close_date holds dates as text: use CAST("close_date" AS DATE) ...` (`TEXT_DATE_HINT`), because the model otherwise calls `parse_date` or `str_to_date`, which DuckDB doesn't have. Both are read from the first `CATEGORY_SCAN_ROWS` rows of each table, once per data source.

Small models often drop the time dimension and return totals only, for example for "Daily sessions trend by source". When a question asks for a breakdown ("daily", "monthly", "by close year", "in each quarter", "month-over-month") but no result column is a date or is named after that period, the agent retries with a hint (`CHECK_TIME_GRAIN`). A measure alias such as `yearly_revenue` doesn't count as a period column, and "monthly salary" doesn't count as a breakdown when the data has a `monthly_salary` column. Neither does "monthly payroll" (or salary, wage, budget, rent, fee) when some column holds per-month amounts. If no retry adds the breakdown, the agent returns the first result rather than failing.

`ADAPTER` (`METALSQL_ADAPTER=<dir>`) loads a LoRA adapter on top of `MODEL_ID` without fusing it. Fusing re-quantizes the 4-bit weights, and in testing that lost the adapter's gains. It is empty by default; `eval/README.md` covers training and testing adapters.

| File | Role |
|---|---|
| `config.py` | Memory budgets, model ID, retry/timeout limits. Every value can be overridden with `METALSQL_<NAME>` |
| `engine/llm_mlx.py` | `MLXInferenceEngine`: a singleton model load (plus an optional LoRA adapter), chat templating, an MLX memory cap and context-budget checks |
| `engine/db.py` | `DuckDBEngine`: source loading, schema introspection and sandboxed execution |
| `engine/sql_guard.py` | Cleans model output and enforces read-only SQL |
| `agent/prompts.py` | Prompt templates for SQL, remediation and the executive summary |
| `agent/orchestrator.py` | `SQLAgent`: the self-healing loop, returning `AgentResult` with the attempt history |
| `app.py` | The Streamlit UI: sidebar data sources, chat, table, SQL viewer, Plotly auto-charts |
| `scripts/make_sample_data.py` | Generates a synthetic retail dataset in `data/sample/` |

## Memory budget (32 GB unified memory)

| Consumer | Budget | Enforced by |
|---|---|---|
| macOS and system | ~6 GB | (reserved) |
| MLX model + 8K KV cache | 17.5 GB | `mx.set_memory_limit` (`MLX_MEMORY_LIMIT_GB`) and an 8K context check |
| DuckDB | 6 GB | `SET memory_limit='6GB'` (`DUCKDB_MEMORY_LIMIT`) |
| Python and Streamlit | ~2.5 GB | `MAX_RESULT_ROWS` caps result materialisation |

## Setup

Requirements: an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync                                   # or: pip install -r requirements.txt
uv run hf download mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit   # one-time, ~17 GB
uv run python scripts/make_sample_data.py # optional demo data
uv run streamlit run app.py
```

To guarantee that nothing is fetched at runtime, start the app with `HF_HUB_OFFLINE=1` after the download. Streamlit usage stats are disabled, and the server binds to `127.0.0.1` (see `.streamlit/config.toml`).

## Data sources

Choose a source in the sidebar:

- **A `.duckdb` file** is opened with `read_only=True`.
- **A single `.parquet` or `.csv` file** is exposed as a view.
- **A SQLite file** has its tables copied into in-memory DuckDB, so DuckDB's networked sqlite extension isn't needed.
- **A directory** turns each top-level file into a table. Each sub-directory of Parquet files becomes one hive-partitioned table.
- **Uploaded files** are saved under `data/uploads/` and added to the current in-memory workspace.

## Guardrails

- **Read-only guard:** a query must be a single statement that starts with `SELECT`/`WITH`. It is rejected if it contains `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `ATTACH`, `COPY`, `IMPORT`, `EXPORT`, `EXECUTE`, `PRAGMA`, `INSTALL`, `LOAD`, `SET` or similar keywords. String literals, quoted identifiers and comments are masked before the check. The model receives the rejection reason as feedback.
- **Timeout:** a query is interrupted after 30 s with `connection.interrupt()`, and the connection stays usable.
- **Context cap:** the schema covers at most 25 tables and 18,000 characters, and the prompt is checked against the 8K context.
- **No network extensions:** `autoinstall_known_extensions = false`.

## Tests

```bash
uv run pytest
```

The tests cover the SQL guard, source loading, schema context, the timeout and row caps, and the self-healing loop (using a fake LLM). They don't need the model weights.
