"""Run every example question through SQLAgent with one model; write results to JSON.

Usage (from the repo root, model chosen via METALSQL_MODEL_ID):
    .venv/bin/python <this file> <out.json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import config  # noqa: E402
from agent.orchestrator import SQLAgent  # noqa: E402
from engine.db import DuckDBEngine  # noqa: E402
from engine.llm_mlx import MLXInferenceEngine  # noqa: E402
from examples import EXAMPLES  # noqa: E402

SOURCES = {
    "data/sample": {"orders", "customers", "products"},
    "data/test/lake": {"employees", "departments", "attendance"},
    "data/test/warehouse.duckdb": {"invoices", "payments"},
    "data/test/crm.sqlite": {"deals", "accounts"},
    "data/test/upload_me": {"support_tickets", "web_traffic"},
}


def source_for(tables: tuple[str, ...]) -> str:
    for src, names in SOURCES.items():
        if set(tables) <= names:
            return src
    raise KeyError(tables)


def main(out: str) -> None:
    import os

    import mlx.core as mx

    t0 = time.perf_counter()
    llm = MLXInferenceEngine(config.MODEL_ID)  # METALSQL_ADAPTER (config.ADAPTER) adds a LoRA adapter
    load_s = time.perf_counter() - t0

    sys.path.insert(0, str(Path(__file__).parent))
    from hard_questions import HARD
    from heldout2_questions import HELDOUT2
    from heldout3_questions import HELDOUT3
    from heldout_questions import HELDOUT

    work = [(source_for(tables), q, "example") for tables, qs in EXAMPLES for q in qs]
    work += [(h["src"], h["q"], "hard") for h in HARD]
    if os.environ.get("METALSQL_EVAL_HELDOUT", "1") != "0":  # METALSQL_EVAL_HELDOUT=0 skips them
        work += [(h["src"], h["q"], "heldout") for h in HELDOUT]
    if os.environ.get("METALSQL_EVAL_HELDOUT2", "1") != "0":  # second held-out set (2026-12-02)
        work += [(h["src"], h["q"], "heldout2") for h in HELDOUT2]
    if os.environ.get("METALSQL_EVAL_HELDOUT3", "1") != "0":  # third held-out set (2026-12-03, blind for v4)
        work += [(h["src"], h["q"], "heldout3") for h in HELDOUT3]
    if os.environ.get("METALSQL_EVAL_LIMIT"):  # quick pipeline check only
        work = work[: int(os.environ["METALSQL_EVAL_LIMIT"])]

    dbs: dict[str, DuckDBEngine] = {}
    rows = []
    for src, q, kind in work:
        db = dbs.setdefault(src, DuckDBEngine(src))
        agent = SQLAgent(llm, db)
        if True:
            t = time.perf_counter()
            r = agent.run(q, summarize=False)
            secs = time.perf_counter() - t
            df = r.dataframe
            rows.append(
                {
                    "question": q,
                    "kind": kind,
                    "source": src,
                    "success": r.success,
                    "attempts": len(r.attempts),
                    "seconds": round(secs, 1),
                    "sql": r.sql,
                    "error": r.error,
                    "n_rows": None if df is None else df.height,
                    "columns": None if df is None else df.columns,
                    "csv": None if df is None else df.head(30).write_csv(),
                    "full": None if df is None else df.write_csv(),
                }
            )
            print(f"[{'ok' if r.success else 'FAIL'}] {len(r.attempts)} att {secs:5.1f}s  {q}", flush=True)

    peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    result = {
        "model": llm.label,
        "load_seconds": round(load_s, 1),
        "peak_mlx_gb": round(peak() / 1024**3, 2),
        "rows": rows,
    }
    Path(out).write_text(json.dumps(result, indent=1))
    ok = sum(r["success"] for r in rows)
    print(f"\n{llm.label}: {ok}/{len(rows)} ran, load {load_s:.0f}s, peak MLX {result['peak_mlx_gb']} GB, "
          f"total {sum(r['seconds'] for r in rows):.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
