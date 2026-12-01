# Schema hints and a time-breakdown check (2026-12-01)

Instead of more fine-tuning (see `../qwen3_4b_ft/`), these runs test three cheap changes aimed at the
app model's most common mistakes. The model is unchanged: `mlx-community/Qwen3-4B-Instruct-2507-4bit`.

| Setting | Change | Mistake it targets |
| --- | --- | --- |
| `MAX_CATEGORY_VALUES` (12) | The schema lists every value of short text columns, e.g. `-- Values of stage: 'Closed Lost', 'Closed Won', ...` | Guessing literals that the 3 sample rows don't show |
| `TEXT_DATE_HINT` | Text columns that hold dates get `-- close_date holds dates as text: use CAST("close_date" AS DATE) ...` | Calling `parse_date` / `str_to_date`, which DuckDB doesn't have |
| `CHECK_TIME_GRAIN` | If the question asks for a breakdown ("monthly", "by close year") and no result column is a date or is named after that period, retry with a hint. If no retry adds it, keep the first result. | Returning totals only, e.g. 5 rows for "Daily sessions trend by source" |

## Results

The same 73 questions as before: 33 examples, 10 hard and 30 held-out. Each run sets all three flags
explicitly; the combined setting was run three times.

| Run | Hard (10) | Held-out (30) | Hard + held-out | Examples (33) | Avg attempts |
| --- | --- | --- | --- | --- | --- |
| `base`: all off | 6 | 17 | 23 | 33 | 1.21 |
| `values`: category values only | 6 | 19 | 25 | 33 | 1.19 |
| `timecheck`: time check only | 7 | 19 | 26 | 33 | 1.29 |
| `datehint`: date hint only | 7 | 20 | 27 | 33 | 1.08 |
| `all1`, `all2`, `all3`: all three | 7 | 25 | **32** | 33 | 1.14 |

The base score matches the three untrained runs in `../qwen3_4b_ft/` (23, 23, 22), and run-to-run noise
is about ±1–2. All three combined runs scored 32, so the +9 is well beyond noise. The best fine-tune
gained 2–6 and broke an example.

**Fixed (11):** "Daily sessions trend by source", "Weekly average bounce rate for the /pricing page",
"Monthly total hours worked by department", "Yearly completed revenue for each product category",
"Number of deals closing in each month of 2026", "For each industry, what share of closed deals were
won?", "Accounts that have lost deals but never won one", "Open deals (not yet won or lost) with a close
date before 2026-03-01", "Cancellation rate by customer region", "Customers who have never returned an
order", "Employees who never worked a shift longer than 10 hours".

**Broken (2), both by the category values:** the longer schema changes the model's greedy output on
unrelated questions.
- "Percentage of high-priority tickets resolved within 8 hours, by channel" divides by all tickets
  instead of the high-priority ones.
- "Average days late per customer" subtracts the day-of-month numbers instead of the dates.

**Still failing (8):** win rate by owner, customers in 2024 but not 2025, the running total by close
month, weighted bounce rate, days from signup to first order, tickets opened on Mondays, and the two above.

## Files

- `base.json` … `all3.json`: every question's SQL, attempts, time and result
- `grade.txt`: `grade.py` output for each run

Reproduce a run from the repo root, for example the combined setting:

```bash
HF_HUB_OFFLINE=1 METALSQL_MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit METALSQL_MLX_MEMORY_LIMIT_GB=6 \
  METALSQL_MAX_CATEGORY_VALUES=12 METALSQL_CHECK_TIME_GRAIN=1 METALSQL_TEXT_DATE_HINT=1 \
  .venv/bin/python eval/compare_models.py /tmp/all.json
```
