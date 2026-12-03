"""Grade the hard and both held-out sets' rows of each result JSON against the reference SQL. Usage: grade.py a.json b.json ..."""

from __future__ import annotations

import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).parent))

import polars as pl  # noqa: E402

from engine.db import DuckDBEngine  # noqa: E402
from hard_questions import HARD  # noqa: E402
from heldout2_questions import HELDOUT2  # noqa: E402
from heldout3_questions import HELDOUT3  # noqa: E402
from heldout_questions import HELDOUT  # noqa: E402


def norm(v, scale=1.0):
    if v is None:
        return None
    try:
        return round(float(v) * scale, 1)
    except (TypeError, ValueError):
        s = str(v).strip()
        return s[:10] if len(s) >= 10 and s[4] == "-" else s  # dates / timestamps -> YYYY-MM-DD


def col_sets(df: pl.DataFrame, scale=1.0):
    return [Counter(norm(v, scale) for v in df[c].to_list()) for c in df.columns]


def grade(h, csv: str | None) -> tuple[bool, str]:
    if csv is None:
        return False, "no result"
    out = pl.read_csv(io.StringIO(csv), infer_schema_length=0)  # all strings; norm() parses
    db = DuckDBEngine(h["src"])
    if h["check"] == "values_any":
        got = [Counter(v for v in c if v is not None) for c in col_sets(out)]
        for alt in h["alts"]:
            want = Counter(v for v in col_sets(db._con.sql(alt).pl())[0] if v is not None)
            if want in got:
                return True, "match"
        return False, "no column equals any accepted answer"
    ref = db._con.sql(h["ref"]).pl()
    if h["check"] == "top":
        want = str(ref[0, 0])
        ok = out.height > 0 and want in [str(v) for v in out.row(0)]
        return ok, f"want top={want!r}, got first row {out.row(0) if out.height else None}"
    if out.height != ref.height:
        return False, f"rows {out.height} vs ref {ref.height}"
    got = col_sets(out)
    for scale in (1.0, h.get("alt_scale", 1.0)):
        want = col_sets(ref, scale)
        # only rescale numeric (non-key) columns: key columns are strings and unaffected by scale
        missing = [i for i, w in enumerate(want) if w not in got]
        if not missing:
            return True, "match" + ("" if scale == 1.0 else f" (x{scale:g})")
    return False, f"ref columns {[ref.columns[i] for i in missing]} not matched"


def main(paths: list[str]) -> None:
    by_q = {h["q"]: h for h in HARD + HELDOUT + HELDOUT2 + HELDOUT3}
    for p in paths:
        data = json.loads(Path(p).read_text())
        print(f"\n### {data['model']}")
        total = n_total = 0
        for kind in ("hard", "heldout", "heldout2", "heldout3"):
            rows = [r for r in data["rows"] if r["kind"] == kind]
            if not rows:
                continue
            score = 0
            for r in rows:
                ok, why = grade(by_q[r["question"]], r["full"])
                score += ok
                print(f"  [{'PASS' if ok else 'fail'}] {r['question']}  -- {why}")
            print(f"  {kind} score: {score}/{len(rows)}")
            total, n_total = total + score, n_total + len(rows)
        print(f"  graded total: {total}/{n_total}")
        attempts = [int(r["attempts"]) for r in data["rows"]]
        print(f"  average attempts per question: {sum(attempts) / len(attempts):.2f}")
        ref4b = Path(__file__).parent / "qwen3_4b.json"
        if ref4b.exists():
            base = {r["question"]: r for r in json.loads(ref4b.read_text())["rows"]}
            same, diff = 0, []
            for r in data["rows"]:
                if r["kind"] != "example":
                    continue
                if r["full"] is None:
                    diff.append(r["question"] + " (no result)")
                    continue
                x = pl.read_csv(io.StringIO(base[r["question"]]["full"]), infer_schema_length=0)
                y = pl.read_csv(io.StringIO(r["full"]), infer_schema_length=0)
                gx, gy = col_sets(x), col_sets(y)
                if x.height == y.height and sum(c in gy for c in gx) >= min(len(gx), len(gy)):
                    same += 1
                else:
                    diff.append(r["question"])
            print(f"  examples matching the checked answers: {same}/{same + len(diff)}")
            for q in diff:
                print(f"    differs (check by hand): {q}")


if __name__ == "__main__":
    main(sys.argv[1:])
