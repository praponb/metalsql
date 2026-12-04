"""Streamlit front end: data source picker, chat, results table, SQL viewer and Plotly charts.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hmac
import logging
import time
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

import config
from agent.orchestrator import AgentResult, SQLAgent
from engine.db import DuckDBEngine
from examples import examples_for

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="MetalSQL – Local BI Agent", page_icon="🦆", layout="wide")


# ----------------------------------------------------------------------- resources
@st.cache_resource(show_spinner=f"Loading {config.MODEL_ID.split('/')[-1]} into unified memory (first run only)…")
def get_llm():
    from engine.llm_mlx import MLXInferenceEngine

    return MLXInferenceEngine(config.MODEL_ID)


def get_db() -> DuckDBEngine:
    if "db" not in st.session_state:
        st.session_state.db = DuckDBEngine(":memory:")
        st.session_state.source_label = "in-memory (empty)"
    return st.session_state.db


def replace_db(source: str) -> None:
    old = st.session_state.get("db")
    st.session_state.db = DuckDBEngine(source)
    st.session_state.source_label = source
    st.session_state.messages = []
    if old is not None:
        old.close()


# -------------------------------------------------------------------------- charts
_TEMPORAL = (pl.Date, pl.Datetime)
_CATEGORICAL = (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean)


def build_chart(df: pl.DataFrame) -> go.Figure | None:
    """Pick a sensible Plotly chart for aggregated or time-series results, else None."""
    if df.is_empty() or df.width < 2 or df.height < 2:
        return None

    temporal = [c for c, t in df.schema.items() if isinstance(t, _TEMPORAL)]
    numeric = [c for c, t in df.schema.items() if t.is_numeric()]
    categorical = [c for c, t in df.schema.items() if isinstance(t, _CATEGORICAL)]
    pdf = df.to_pandas()

    if temporal and numeric:
        x = temporal[0]
        color = next((c for c in categorical if df[c].n_unique() <= 12), None)
        if color:
            fig = px.line(pdf.sort_values(x), x=x, y=numeric[0], color=color, markers=True)
        else:
            fig = px.line(pdf.sort_values(x), x=x, y=numeric[:5], markers=True)
    elif categorical and numeric and df.height <= 50:
        x = categorical[0]
        color = next((c for c in categorical[1:] if df[c].n_unique() <= 12), None)
        if color:
            fig = px.bar(pdf, x=x, y=numeric[0], color=color, barmode="group")
        else:
            fig = px.bar(pdf, x=x, y=numeric[:5], barmode="group")
    elif len(numeric) >= 2 and not categorical and df.height <= 5_000:
        fig = px.scatter(pdf, x=numeric[0], y=numeric[1])
    else:
        return None

    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    return fig


# ------------------------------------------------------------------------ rendering
def render_result(result: AgentResult, key: str) -> None:
    if result.summary:
        st.markdown(result.summary)

    if result.success and result.dataframe is not None:
        df = result.dataframe
        if df.shape == (1, 1):
            value = df.item()
            st.metric(df.columns[0], f"{value:,}" if isinstance(value, (int, float)) else str(value))
        else:
            fig = build_chart(df)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key=f"chart-{key}")
            st.dataframe(df, use_container_width=True, hide_index=True)
        caption = f"{df.height:,} rows × {df.width} columns"
        if result.truncated:
            caption += f" (truncated to the first {config.MAX_RESULT_ROWS:,} rows)"
        st.caption(caption)
    elif result.error:
        st.error(result.error)

    if result.sql:
        with st.expander("Executed SQL" if result.success else "Last attempted SQL"):
            st.code(result.sql, language="sql")

    if len(result.attempts) > 1:
        with st.expander(f"Self-healing history ({len(result.attempts)} attempts)"):
            for a in result.attempts:
                status = "✅" if a.success else "❌"
                temp = f" · temperature {a.temperature:.1f}" if a.temperature is not None else ""
                st.markdown(f"**Attempt {a.number}** {status} · {a.seconds:.1f}s{temp}")
                st.code(a.sql or "(empty)", language="sql")
                if a.error:
                    st.caption(a.error)


# ------------------------------------------------------------------------- examples
MAX_MAIN_EXAMPLES = 6


def ask(question: str) -> None:
    """Button callback: queue an example question to be answered on this rerun."""
    st.session_state.pending_question = question


def example_buttons(questions: list[str], key: str, container=st) -> None:
    for i, q in enumerate(questions):
        container.button(q, key=f"example-{key}-{i}", on_click=ask, args=(q,), use_container_width=True)


# -------------------------------------------------------------------------- sidebar
def sidebar() -> None:
    db = get_db()
    st.sidebar.header("Data source")

    path = st.sidebar.text_input(
        "Local path",
        placeholder="~/data/lake  ·  warehouse.duckdb  ·  sales.parquet",
        help="A .duckdb file (opened read-only), a Parquet/CSV/SQLite file, or a directory of them.",
    )
    if st.sidebar.button("Load path", use_container_width=True, disabled=not path):
        try:
            replace_db(str(Path(path).expanduser()))
            st.sidebar.success(f"Loaded {len(st.session_state.db.list_tables())} table(s).")
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Could not load: {exc}")

    uploads = st.sidebar.file_uploader(
        "…or add files",
        type=["parquet", "csv", "tsv", "sqlite", "sqlite3", "db"],
        accept_multiple_files=True,
        help="Files are saved under data/uploads and never leave this machine.",
    )
    if uploads and st.sidebar.button("Add uploaded files", use_container_width=True):
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        if db.db_path != ":memory:" and Path(db.db_path).suffix.lower() in {".duckdb", ".ddb"}:
            replace_db(":memory:")  # .duckdb sources are read-only; start a fresh workspace
            db = get_db()
        for up in uploads:
            target = config.UPLOAD_DIR / Path(up.name).name
            target.write_bytes(up.getbuffer())
            try:
                names = db.register_file(target)
                st.sidebar.success(f"{up.name} → {', '.join(names)}")
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"{up.name}: {exc}")
        st.session_state.source_label = "in-memory + uploads"

    sample_dir = config.DATA_DIR / "sample"
    if sample_dir.exists() and st.sidebar.button("Load sample data", use_container_width=True):
        replace_db(str(sample_dir))

    st.sidebar.divider()
    st.sidebar.caption(f"Source: `{st.session_state.get('source_label', '')}`")
    tables = get_db().list_tables()
    if tables:
        with st.sidebar.expander(f"Tables ({len(tables)})", expanded=False):
            for t in tables:
                st.markdown(f"- `{t}`")
        with st.sidebar.expander("Schema context sent to the model"):
            st.code(get_db().get_schema_context(), language="sql")
        examples = examples_for(tables)
        if examples:
            with st.sidebar.expander(f"Example questions ({len(examples)})"):
                example_buttons(examples, "side")

    st.sidebar.divider()
    st.session_state.summarize = st.sidebar.toggle("Executive summary", value=config.ENABLE_SUMMARY)
    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    adapter = f" + adapter `{Path(config.ADAPTER).name}`" if config.ADAPTER else ""
    st.sidebar.caption(
        f"Model: `{config.MODEL_ID}`{adapter}  \nDuckDB: {config.DUCKDB_MEMORY_LIMIT} · {config.DUCKDB_THREADS} threads · "
        f"{config.QUERY_TIMEOUT_SECONDS:.0f}s timeout · {config.MAX_RETRIES} retries"
    )


# ----------------------------------------------------------------------------- auth
def require_password() -> None:
    """Stop the script until the user enters METALSQL_APP_PASSWORD (no-op when it is unset).

    Set it whenever the app is reachable beyond localhost, e.g. through a Cloudflare Tunnel:
    the full app can read any local file the Streamlit process can.
    """
    expected = config.APP_PASSWORD
    if not expected or st.session_state.get("authenticated"):
        return

    st.title("🦆 MetalSQL")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(password.encode(), expected.encode()):
            st.session_state.authenticated = True
            st.rerun()
        time.sleep(1)  # slow down guessing
        st.error("Wrong password.")
    st.stop()


# ----------------------------------------------------------------------------- main
def main() -> None:
    require_password()

    st.title("🦆 MetalSQL")
    st.caption("Private, offline Text-to-SQL analytics · MLX + DuckDB · nothing leaves this Mac")

    sidebar()
    messages: list[dict] = st.session_state.setdefault("messages", [])

    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_result(msg["result"], key=str(i))

    pending = st.session_state.pop("pending_question", None)
    if not messages and not pending:
        tables = get_db().list_tables()
        examples = examples_for(tables)
        if not tables:
            st.info("Load a data source from the sidebar to get started.")
        elif examples:
            st.markdown("**Try an example question:**")
            left, right = st.columns(2)
            shown = examples[:MAX_MAIN_EXAMPLES]
            example_buttons(shown[0::2], "main-l", left)
            example_buttons(shown[1::2], "main-r", right)
            if len(examples) > MAX_MAIN_EXAMPLES:
                st.caption(f"More in the sidebar under **Example questions ({len(examples)})**.")

    question = st.chat_input("Ask a question about your data…") or pending
    if not question:
        return

    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not get_db().list_tables():
            result = AgentResult(question=question, success=False, error="No data loaded yet — pick a source in the sidebar.")
        else:
            agent = SQLAgent(get_llm(), get_db())
            with st.spinner("Thinking in SQL…"):
                result = agent.run(question, summarize=st.session_state.get("summarize", config.ENABLE_SUMMARY))
        render_result(result, key=str(len(messages)))
    messages.append({"role": "assistant", "result": result})


main()
