"""Summarize repeated test runs per checkpoint (files <name><k>_r<n>.json from run_ft.sh with EVAL_REPEATS > 1).

For each checkpoint: graded score per run (hard + held-out + held-out 2), the mean, examples matching
the checked answers, average attempts, and the questions it wins or loses against checkpoint 0 (the
untrained model in the same run) by majority over the runs.
Usage: summarize_repeats.py <results dir> [--baseline <dir>]
--baseline takes checkpoint 0 from another directory's ckpt0_r*.json (e.g. the untrained model re-tested on newer code).
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).parent))

import polars as pl  # noqa: E402

from grade import col_sets, grade  # noqa: E402
from hard_questions import HARD  # noqa: E402
from heldout2_questions import HELDOUT2  # noqa: E402
from heldout3_questions import HELDOUT3  # noqa: E402
from heldout_questions import HELDOUT  # noqa: E402

ALL_GRADED = ("hard", "heldout", "heldout2", "heldout3")
KIND_SHORT = {"hard": "hard", "heldout": "ho", "heldout2": "ho2", "heldout3": "ho3"}


def example_matches(rows, base):
    out = {}
    for r in rows:
        if r["kind"] != "example":
            continue
        if r["full"] is None:
            out[r["question"]] = False
            continue
        x = pl.read_csv(io.StringIO(base[r["question"]]["full"]), infer_schema_length=0)
        y = pl.read_csv(io.StringIO(r["full"]), infer_schema_length=0)
        gx, gy = col_sets(x), col_sets(y)
        out[r["question"]] = x.height == y.height and sum(c in gy for c in gx) >= min(len(gx), len(gy))
    return out


def main(results: str, baseline: str | None = None) -> None:
    by_q = {h["q"]: h for h in HARD + HELDOUT + HELDOUT2 + HELDOUT3}
    base = {r["question"]: r for r in json.loads((Path(__file__).parent / "qwen3_4b.json").read_text())["rows"]}
    runs = defaultdict(list)  # checkpoint -> [per-run dict]
    files = sorted(Path(results).glob("*_r*.json"))
    if baseline:
        files = [p for p in files if not p.stem.startswith("ckpt0_")] + sorted(Path(baseline).glob("ckpt0_r*.json"))
    present_kinds = set()
    for p in files:
        m = re.fullmatch(r"(.+?)(\d+)_r(\d+)", p.stem)
        if not m:
            continue
        rows = json.loads(p.read_text())["rows"]
        present_kinds.update(r["kind"] for r in rows if r["kind"] in ALL_GRADED)
        passed = {r["question"]: grade(by_q[r["question"]], r["full"])[0] for r in rows if r["kind"] in ALL_GRADED}
        kinds = {k: sum(passed[r["question"]] for r in rows if r["kind"] == k) for k in ALL_GRADED}
        ex = example_matches(rows, base)
        runs[int(m.group(2))].append({
            "run": int(m.group(3)), "passed": passed, "kinds": kinds, "total": sum(kinds.values()),
            "orig70": sum(kinds[k] for k in ("hard", "heldout", "heldout2")),
            "n": len(passed), "examples": sum(ex.values()), "n_examples": len(ex),
            "ex_diff": [q for q, ok in ex.items() if not ok],
            "attempts": sum(int(r["attempts"]) for r in rows) / len(rows),
        })

    active = tuple(k for k in ALL_GRADED if k in present_kinds) or ("hard", "heldout", "heldout2")
    kind_hdr = "/".join(KIND_SHORT[k] for k in active) + " (mean)"
    has_ho3 = "heldout3" in active
    print("Graded = " + " + ".join(active) + ". Examples = matching the checked Qwen3-4B answers (differences need a hand check).\n")
    extra_hdr = f" {'orig70':>6}" if has_ho3 else ""
    print(f"{'ckpt':>4}  {'graded per run':<18} {'mean':>5}  {'vs ckpt0':>8}{extra_hdr}  {kind_hdr:<24} {'examples per run':<18} {'attempts':>8}")
    base_mean = None
    for k in sorted(runs):
        rs = sorted(runs[k], key=lambda d: d["run"])
        mean = sum(d["total"] for d in rs) / len(rs)
        base_mean = mean if k == 0 else base_mean
        kinds = "/".join(f"{sum(d['kinds'][g] for d in rs) / len(rs):.1f}" for g in active)
        delta = "" if k == 0 or base_mean is None else f"{mean - base_mean:+.1f}"
        extra = f" {sum(d['orig70'] for d in rs) / len(rs):6.1f}" if has_ho3 else ""
        print(f"{k:>4}  {', '.join(str(d['total']) for d in rs):<18} {mean:5.1f}  {delta:>8}{extra}  {kinds:<24} "
              f"{', '.join(str(d['examples']) for d in rs):<18} {sum(d['attempts'] for d in rs) / len(rs):8.2f}")
    n = runs[min(runs)][0]["n"] if runs else 0
    print(f"\n(out of {n} graded questions per run)")

    if 0 not in runs:
        return
    def majority(rs, q):
        return sum(d["passed"].get(q, False) for d in rs) * 2 > len(rs)
    for k in sorted(runs):
        if k == 0:
            continue
        gained = [q for q in by_q if majority(runs[k], q) and not majority(runs[0], q)]
        lost = [q for q in by_q if majority(runs[0], q) and not majority(runs[k], q)]
        diffs = defaultdict(int)
        for d in runs[k]:
            for q in d["ex_diff"]:
                diffs[q] += 1
        print(f"\n## checkpoint {k}: wins {len(gained)}, losses {len(lost)} (majority of runs, vs checkpoint 0)")
        for q in gained:
            print(f"  + {q}")
        for q in lost:
            print(f"  - {q}")
        for q, c in sorted(diffs.items()):
            print(f"  example differs in {c} of {len(runs[k])} runs (check by hand): {q}")
    diffs0 = defaultdict(int)
    for d in runs[0]:
        for q in d["ex_diff"]:
            diffs0[q] += 1
    if diffs0:
        print("\n## checkpoint 0 examples that differ")
        for q, c in sorted(diffs0.items()):
            print(f"  differs in {c} of {len(runs[0])} runs: {q}")


if __name__ == "__main__":
    args = sys.argv[1:]
    base_dir = None
    if "--baseline" in args:
        i = args.index("--baseline")
        base_dir = args[i + 1]
        del args[i:i + 2]
    main(args[0], base_dir)
