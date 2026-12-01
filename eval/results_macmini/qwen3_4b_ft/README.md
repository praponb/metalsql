# Qwen3-4B LoRA fine-tune results (2026-12-01)

Can LoRA fine-tuning improve the app's model, `mlx-community/Qwen3-4B-Instruct-2507-4bit`?
**Not reliably with this data.** Adapters gained 2–6 points on the hard and held-out questions, but the
gains were unstable, often broke an example question, and disappeared once the best adapter was fused
into a standalone model. Qwen3-4B stays the app's model, unchanged.

## Setup

- **Test:** 33 example questions + 10 hard (`hard_questions.py`) + **30 new held-out questions**
  (`heldout_questions.py`, written before training and never trained on), graded with `grade.py`.
- **Data:** `ft_data_v2/`, built by `build_train_v2.py`. It has v1's own pairs plus pairs aimed at the
  base model's mistakes: time periods, rates, "A but not B", and DuckDB date handling. It also has 150
  fix-the-error examples in the app's retry format, with real DuckDB errors.
- **Training:** LoRA on 16 layers, 2 epochs, 4 checkpoints, `max-seq-length` 1280 (`run_ft.sh` with
  environment settings).
- **Bar for a winner:**
  - examples stay 33/33, or every flagged difference is correct on a hand check
  - hard + held-out at least 3 above the base model in the same run
  - no more attempts per question than the base model

## Results

| Run | Model | Hard | Held-out | Hard + held-out | Examples (hand-checked) | Attempts |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | Qwen3-4B | 6/10 | 17/30 | 23 | 33/33 | 1.21 |
| 1: lr 2e-5, 100 public pairs | Qwen3-4B (ckpt0) | 7/10 | 16/30 | 23 | 33/33 | 1.21 |
| | ckpt1 | 7/10 | 21/30 | 28 | ✗ 1 broken | 1.04 |
| | ckpt2 | 6/10 | 20/30 | 26 | ✗ 1 broken | 1.05 |
| | ckpt3 | 8/10 | 21/30 | 29 | ✗ 1 broken | 1.08 |
| | ckpt4 | 8/10 | 18/30 | 26 | ✓ | 1.04 |
| | ckpt4 fused | 9/10 | 18/30 | 27 | ✗ 1 broken | 1.08 |
| 2: lr 1e-5, no public pairs | Qwen3-4B (ckpt0) | 6/10 | 16/30 | 22 | 33/33 | 1.21 |
| | ckpt1 | 6/10 | 18/30 | 24 | ✗ 1 broken | 1.05 |
| | ckpt2 | 7/10 | 19/30 | 26 | ✗ 1 broken | 1.07 |
| | ckpt3 | 7/10 | 20/30 | 27 | ✗ 1 broken | 1.10 |
| | ckpt4 | 7/10 | 19/30 | 26 | ✓ | 1.14 |
| | ckpt4 fused | 6/10 | 16/30 | 22 | ✗ 1 broken | 1.12 |

**Broken examples:**
- **"Outstanding balance by customer"** (most of them): returns one row per invoice and payment instead
  of one balance per customer.
- **"Which priority has the most tickets resolved in under 4 hours?"** (run 1 ckpt1): sorts the
  priorities alphabetically instead of by count.

The other flagged differences were correct on a hand check: months shown as dates, and ticket IDs
instead of hours.

## What we learned

- **Retries improved everywhere:** average attempts fell from 1.21 to 1.04–1.14 in every checkpoint. The
  model learned to fix failed SQL from DuckDB's error instead of repeating it, for example `CAST(close_date
  AS DATE)` instead of `parse_date` or `str_to_date`.
- **Wins and losses churn:** run 1 ckpt4 gained 10 questions and lost 7, mostly window functions (running
  totals, month-over-month changes, cumulative counts).
- **Noise is about ±1–2:** the untrained model alone scored 23, 23 and 22 across the three runs, so gains of
  2–4 are close to run-to-run variation.
- **Fusing re-quantizes the 4-bit weights,** and both fused models lost the adapter's gains or broke an
  example. Serving an unfused adapter would need app support for loading adapters, which doesn't exist.
- **Two crm held-out questions need the stage names** `'Closed Won'`/`'Closed Lost'`, which the schema's
  sample rows don't show. Training teaches them, so gains there are partly knowledge of this dataset.

## Files

- `base_4b.json`, `base_grade.txt`: untrained baseline on all 73 questions
- `run1/`, `run2/`: `ckpt0-4.json` (`ckpt0` is the untrained model in the same run), `fused_ckpt4.json`,
  and `grade.txt`
