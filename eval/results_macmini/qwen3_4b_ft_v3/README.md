# Qwen3-4B LoRA fine-tune v3 results (2026-12-02)

Can LoRA fine-tuning improve the app's model, `mlx-community/Qwen3-4B-Instruct-2507-4bit`, now that the
schema hints from PR #8 are in? **Yes, on this test set: run 1's last checkpoint scored +7.7 of 70 over the
untrained model** (60.3 against 52.7, mean of 3 test runs), with all 33 examples still correct and fewer retries. It runs as an unfused adapter.
**Repeating that training with 3 other seeds** gave +4.3 to +7.3 at the same checkpoint, so the gain is real,
but each repeat broke one of the 33 examples. Run 1's checkpoint 4 stays the one to use (see *Seed repeats*).
The app's default doesn't change: `METALSQL_ADAPTER` is empty unless you set it.

## What changed since the first 4B fine-tune (`../qwen3_4b_ft/`)

The 1 Dec attempt gave unstable gains of +2 to +6 that disappeared after fusing. Three changes for v3:

1. **Training prompts match the app.** Since PR #8 the schema lists category values and notes text dates.
   `build_train_v3.py` builds every prompt from the current `get_schema_context()`; v2's data predates it.
2. **No fusing.** Fusing re-quantizes the 4-bit weights and lost the gains last time. The app can now load
   an adapter on top of the base model (`ADAPTER` / `METALSQL_ADAPTER` in `config.py`, `engine/llm_mlx.py`).
3. **More test questions.** `heldout2_questions.py` adds 30 held-out questions, written before the v3
   data and never trained on. Each test run grades 70 questions (hard 10, held-out 30, held-out 2 30), plus
   the 33 examples.

## Data: `ft_data_v3/` (671 train, 60 validation)

Everything from v2, rebuilt with the current prompt, plus pairs aimed at what the model still got wrong
after PR #8:

| Group | Pairs |
| --- | --- |
| v1 templates and hand-written pairs | 169 |
| v2 time-period, rate and anti-join / DuckDB-date pairs | 91 |
| Window functions over time: running totals, change and percent change from the previous period | 79 |
| Share of total and rank by group | 21 |
| Top N per group (`QUALIFY ROW_NUMBER() ...`) | 12 |
| Rates whose denominator is filtered | 35 |
| Hand-written: "A but not B", day of week, date differences, one-to-many joins aggregated before joining | 24 |
| Fix-the-error examples (real DuckDB errors, the app's retry prompt) | 150 |
| Time-breakdown retries (the app's retry prompt when a period is missing) | 50 |
| Public pairs (`b-mc2/sql-create-context`, CC BY 4.0) | 100 |

The leakage guard is v1's guard: no pair may give the same result as a test question, and no pair may
share at least half its words with one (0.6 before). It covers the examples, hard, held-out and held-out 2
questions. The builder also drops pairs with an empty result (8 of v2's anti-join pairs returned nothing on
this data) and pairs whose own answer the app's time-breakdown check would reject.

## Training

LoRA on the last 16 layers, batch 1, 2 epochs, a checkpoint every half epoch, max sequence 1,536 tokens
(the longest example is 1,291), `run_ft.sh`. Each checkpoint was tested 3 times (`EVAL_REPEATS=3`), and
`summarize_repeats.py` compares it with checkpoint 0, the untrained model in the same run.

- **Run 1:** lr 2e-5, all 4 checkpoints.
- **Run 2:** lr 1e-5, checkpoints 2 and 4 only (see *Speed* below), against run 1's untrained results.

## Results

Graded = hard + held-out + held-out 2, out of 70. Examples were hand-checked where they differ from the
checked Qwen3-4B answers.

| Run | Checkpoint | Graded per test run | Mean | vs untrained | Hard / held-out / held-out 2 | Examples | Attempts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| – | untrained | 52, 52, 54 | 52.7 | | 7.0 / 25.3 / 20.3 | 33/33 | 1.17 |
| 1 (lr 2e-5) | 1 | 51, 52, 51 | 51.3 | −1.3 | 8.0 / 23.3 / 20.0 | ✗ 32/33 by hand: "Average hours worked per day by city" returns 1.0 | 1.08 |
| | 2 | 55, 55, 55 | 55.0 | +2.3 | 8.0 / 26.0 / 21.0 | ✗ "Outstanding balance" in 2 of 3 runs | 1.09 |
| | 3 | 55, 55, 55 | 55.0 | +2.3 | 9.0 / 27.0 / 19.0 | 32/33 → 33/33 by hand | 1.11 |
| | **4** | **60, 60, 61** | **60.3** | **+7.7** | **9.0 / 28.0 / 23.3** | **33/33 by hand** | **1.09** |
| 2 (lr 1e-5) | 2 | 54, 54, 55 | 54.3 | +1.7 | 8.0 / 25.3 / 21.0 | 31/33 → 33/33 by hand | 1.12 |
| | 4 | 57, 56, 56 | 56.3 | +3.7 | 10.0 / 24.3 / 22.0 | 30/33 → 33/33 by hand | 1.11 |

**Run 1, checkpoint 4** passes every part of the bar set before training: examples all correct, at least
+3 over the untrained model in the same run, and no more attempts.

- **Wins (11, majority of runs):** "Win rate by owner, counting only closed deals", "Running total of Closed
  Won deal amount by close month", "Which customers placed orders in 2024 but none in 2025?", "Percentage of
  high-priority tickets resolved within 8 hours, by channel", "Average days late per customer", "Average
  resolution hours for tickets opened on Mondays", "Change in tickets opened compared with the previous
  month", "Of the completed orders, what share had a quantity of 3 or more", "Employees with a shift over 10
  hours in January 2026 but not in February", "Total sessions on the /docs page for each day of the week",
  "Average deal amount for deals closing on a Friday, by stage".
- **Losses (3):** "Which department spends the largest share of its annual budget on salaries?", "Running
  total of sessions by week for the /signup page", "Number of customers who placed their first order within
  60 days of signing up, by segment".
- **Example differences, both correct by hand:** "Total hours worked per month in 2026" shows months as
  dates instead of month numbers; "Top 5 slowest tickets" lists ticket IDs instead of hours (the same 5
  tickets).
- **Held-out 2**, written before this data, gained +3.0 (20.3 → 23.3); hard +2.0, held-out +2.7.
- **Cost:** peak MLX memory 3.13 GB with the adapter against 2.81 GB without; a test run took about 20
  minutes against 27, because it needs fewer retries.

**Run 2, checkpoint 4** (lr 1e-5) also passes, but by less: +3.7, all 10 hard questions right, 33/33
examples after a hand check (its third difference, "Which priority has the most tickets resolved in under
4 hours?", lists every priority with the right one first). It wins 9 and loses 5, including "For each
industry, what share of closed deals were won?" and "Total invoiced amount and total paid amount for each
customer". **Run 1, checkpoint 4 is the one to use.**

**After the payroll fix** (see below), run 1's checkpoint 4 answers "Each department's share of the
company's total monthly payroll" correctly in 3 of 3 tries. The untrained model returns the right shares
but labels departments by ID, which the grader doesn't accept. The scores above were measured before the
fix and are unchanged.

## Seed repeats (2026-12-03)

Is +7.7 a lucky draw? Run 1 was trained 3 more times with identical settings and data, changing only the
seed (`SEED=11`, `23`, `42`; run 1 used 7), which changes the example order and the LoRA starting weights.
Every checkpoint was tested 3 times. These test runs include the payroll fix, so the untrained model was
re-tested 3 times on the same code (`base_fixed/`): **52, 52, 52**. The fix doesn't help it (it still labels
departments by ID), so the old baseline (52.7) was already fair. The gains below are against 52.0.

| Checkpoint | Run 1 (seed 7) | Seed 11 | Seed 23 | Seed 42 | Mean | vs untrained |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 51.3 | 51.3 | 55.0 | 50.7 | 52.1 | +0.1 |
| 2 | 55.0 | **61.0** | 55.0 | 59.0 | 57.5 | +5.5 |
| 3 | 55.0 | 58.0 | 56.0 | **59.3** | 57.1 | +5.1 |
| 4 | **60.3** | 59.3 | **58.7** | 56.3 | **58.7** | **+6.7** |

Bold = each training's best checkpoint. Hand check of the 33 examples (majority of the 3 test runs) and
average attempts for checkpoint 4:

| Training | Checkpoint 4 graded | Examples by hand | Broken example | Attempts |
| --- | --- | --- | --- | --- |
| Run 1 | 60, 60, 61 | 33/33 | – | 1.09 |
| Seed 11 | 60, 59, 59 | 32/33 | "Top 5 slowest tickets" sorted by priority first, or an invented column (2 of 3 runs) | 1.13 |
| Seed 23 | 59, 58, 59 | 32/33 | "Outstanding balance by customer" gives one row per invoice (3 of 3) | 1.08 |
| Seed 42 | 57, 56, 56 | 32/33 | "Outstanding balance by customer": an inner join that drops unpaid invoices, or an error (2 of 3); 2 more examples fail in 1 run | 1.20 |

The untrained model makes 1.17 attempts per question.

- **The gain repeats.** Every training gains at checkpoint 4, by +4.3 to +8.3. Averaged over the 4 trainings,
  checkpoints 2–4 gain +5 to +7 and checkpoint 1 nothing. 8 questions are won by all 4 trainings at
  checkpoint 4 (time windows, "A but not B", day-of-week and filtered rates); 2 are lost by all 4: "Which
  department spends the largest share of its annual budget on salaries?" and "Number of customers who
  placed their first order within 60 days of signing up, by segment".
- **The best checkpoint moves.** Each training peaks at a different checkpoint (4, 2, 4 and 3), so which
  checkpoint is best depends on the draw. Checkpoint 4 has the best mean.
- **Only run 1 keeps every example.** Each seed's checkpoint 4 breaks one example; "Outstanding balance by
  customer" breaks in 5 of the 16 trained checkpoints. Seed 42's checkpoint 4 also needs more attempts than
  the untrained model. Of the other checkpoints, seed 11's checkpoint 2 (61.0, 33/33 by hand) and seed 42's
  checkpoints 2 and 3 (59.0 and 59.3, 33/33) keep every example; none beats run 1's checkpoint 4 by the +2
  agreed beforehand (62.3), so nothing was switched.
- **What this means.** Fine-tuning reliably adds about +5 to +7 of 70 on these questions, but a given
  training run can break an example the untrained model gets right, so every new adapter needs the
  example check before use. **Run 1's checkpoint 4 remains the recommended adapter.**

The example check differences that were judged correct: months shown as dates ("Total hours worked per
month in 2026"), ticket IDs instead of hours (the same 5 tickets), and the total sessions for every source
with the top one first ("Which source brings the most sessions to /pricing?"). Seed 42's checkpoint 3 lists
every priority with its count, in alphabetical order, for "Which priority has the most tickets resolved in
under 4 hours?": counted as correct, though it doesn't name the answer. Seed 23's checkpoint 2 broke "Weekly
total sessions" (daily totals) and its checkpoint 3 broke "Outstanding balance" and "/pricing".

## What we learned

- **Repeat runs barely vary.** The first attempt is greedy (temperature 0), so only questions that need a
  retry can change. Between test runs, 96–101 of 103 answers were the same SQL. The 3 repeats confirm the
  scores are not luck from random retries, but they say nothing about questions outside the test set. More
  test questions would help more than more repeats.
- **Validation loss doesn't pick the best checkpoint.** Run 1's validation loss was lowest after epoch 1
  (0.046) and rose to 0.08–0.11 in epoch 2, yet the last checkpoint tested best. Test on the questions, not
  on validation loss.
- **Earlier checkpoints churn.** Checkpoints 1–3 won 8–11 questions but lost 6–9, mostly window functions,
  rates and the "Outstanding balance" example; checkpoint 4 lost only 3.
- **A bug in the time-breakdown check.** Held-out 2's "Each department's share of the company's total
  monthly payroll" was retried into one row per month, because "monthly payroll" read as a request for a
  monthly breakdown. Fixed in this PR (a period word before payroll, salary, wage, budget, rent or fee is
  not a breakdown when a `monthly_...`-style column exists); these test runs used the code before the fix.
- **Speed:** training ran at 4–7 s per step and a test question took about 16 s untrained, 4–5 times
  slower than on 1 Dec on the same Mac mini. Nothing else was using the GPU and the cause wasn't found, so
  run 2 tested only 2 checkpoints.

## Using the adapter

```bash
METALSQL_ADAPTER=<run dir>/ckpt4 streamlit run app.py --server.port 8504 --server.address 127.0.0.1
```

The adapter (about 29 MB) is not in the repo. The sidebar shows `+ adapter ckpt4` when one is loaded.

## Files

- `run1/`: `ckpt<k>_r<n>.json` (every question's SQL, attempts, time and result for checkpoint k, test
  run n), `grade.txt`, `summary.txt` (`summarize_repeats.py`)
- `run2/`: the same for checkpoints 2 and 4; its summary uses run 1's `ckpt0_r*.json` as the baseline
- `seed11/`, `seed23/`, `seed42/`: the seed repeats, checkpoints 1–4. `summary.txt` compares with run 1's
  untrained results, `summary_fixed_baseline.txt` with `base_fixed/`
- `base_fixed/`: the untrained model re-tested 3 times with the payroll fix
- `run1/summary_fixed_baseline.txt`: run 1 against `base_fixed/`
