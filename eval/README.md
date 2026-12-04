# Model evaluation and LoRA fine-tuning

Tools for comparing local models on MetalSQL's own agent loop, and for LoRA fine-tuning a model on
DuckDB text-to-SQL pairs. Everything runs through the real `SQLAgent` (`agent/orchestrator.py`) and
`MLXInferenceEngine`, so retries, the SQL guard and the prompts are the same as in the app.

Run every command from the repo root with the app's `.venv`. The data folders from
`scripts/make_sample_data.py` and `scripts/make_test_data.py` must exist.

## Test set: 43 questions

- **33 example questions** from `examples.py`. These were worded and checked against Qwen3-4B, so they
  favour it. `grade.py` compares each answer's values with the checked Qwen3-4B answers in
  `qwen3_4b.json`. It flags differences for a hand check, because some differences are still correct
  (for example, year and month in separate columns).
- **10 harder, untuned questions** in `hard_questions.py`, each with hand-written reference SQL. These
  are graded automatically by value, ignoring column names and order.

```bash
# one model, every question; peak memory and timing included
HF_HUB_OFFLINE=1 METALSQL_MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit METALSQL_MLX_MEMORY_LIMIT_GB=6 \
  .venv/bin/python eval/compare_models.py /tmp/qwen3_4b.json
.venv/bin/python eval/grade.py /tmp/qwen3_4b.json eval/results_m2/*.json
```

`METALSQL_ADAPTER=<dir>` loads a LoRA adapter on top of the model (the app's `ADAPTER` setting, unfused). `METALSQL_EVAL_LIMIT=<n>` runs only
the first n questions (for a quick pipeline check).

## Results on the M2 MacBook Air (16 GB), 2026-11-30

One greedy run of each model, Qwen3-4B's settings from `.env`, and an 8 GB MLX limit for the 9B models.
The results JSONs hold every question's SQL, attempt count, time and result.

| Model | Examples (33) | Hard (10) | Total | Avg time per question | Peak MLX memory |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B-Instruct-2507 4-bit (current) | 33 | 6 | 39/43 | 5.0 s | 2.8 GB |
| Qwen3.5-9B 4-bit (`mlx-community`) | 31 | 8 | 39/43 | 7.8 s | 5.6 GB |
| Qwen3.8-9B distill 4-bit (`keXjos`, community) | 31* | 6 | 37/43 | 8.1 s | 5.6 GB |

\* `grade.py` flags 3 Qwen3.8 examples as different from Qwen3-4B. A hand check found that one of them
(tickets per month, with year and month in separate columns) is correct.

Neither 9B model is clearly better than Qwen3-4B. The 9B models tend to pick the wrong time period
(daily instead of monthly or yearly), which gives a plausible but wrong answer. All three models fail the
running-total question. Qwen3-4B stays the app's model.

## LoRA fine-tuning of Qwen3.8-9B: `run_ft.sh`

```bash
zsh eval/run_ft.sh 2>&1 | tee ft.log
```

1. Downloads `keXjos/Qwen3.8-9B-mlx-4Bit` if it isn't in the Hugging Face cache (about 5 GB).
2. Finds the largest number of LoRA layers (8, 4, 2, 1) that fits in memory, using the 5 longest
   training examples in `probe_data/`.
3. Trains 3 epochs (batch 1, learning rate 1e-4, `--mask-prompt`, `--grad-checkpoint`), saving an
   adapter after each epoch.
4. Runs the 43-question test on epoch 0 (no adapter) and epochs 1-3, with SQL generation capped at 512
   tokens, then writes `results/grade.txt`.

Outputs (`results/`, `adapters/`, `epoch1-3/`) are written next to the script and are git-ignored.

**Memory:** Qwen3.5/3.8 use gated-delta "linear attention" layers. In training mode `mlx-lm` 0.32 runs
those layers in a token-by-token loop that stores a 32×128×128 float32 state for every token. A 16 GB Mac
can only train LoRA on the last layer (a full-attention layer); 2 layers already run out of GPU memory at
batch 1 and 512 tokens. Use the 32 GB Mac mini, preferably when no other training job is running.

### Training data: `ft_data/` (458 train, 41 validation), built by `build_train.py`

- **199 own pairs** on this app's datasets: template pairs (measures × dimensions × filters, including
  time × category) plus about 45 hand-written ones (running totals, rates, anti-joins, top-N per group,
  month-over-month, HAVING, salary bands). Each SQL was run through the app's guarded executor.
- **Leakage guard:** a pair is rejected if its result equals the answer to any of the 43 test questions,
  or if its wording overlaps a test question by 60% or more (18 were rejected). By design there is
  nothing on deals by close month, win rate on deals, daily web traffic by source, or budget share.
- **300 public pairs** from [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context)
  (CC BY 4.0), kept only if DuckDB accepts the SQL against the given `CREATE TABLE` statements.

To rebuild, download `sql_create_context_v4.json` into `eval/public_data/` (git-ignored) and run
`.venv/bin/python -I eval/build_train.py eval/ft_data`.

## Held-out questions and training data v2 (Qwen3-4B fine-tune, 2026-12-01)

- **`heldout_questions.py`:** 30 more questions with reference SQL, never used for training. They cover
  time periods, rates with a filtered denominator, "A but not B", and DuckDB date handling.
  `compare_models.py` runs them by default (`METALSQL_EVAL_HELDOUT=0` skips them), and `grade.py`
  prints a `heldout score` and the average attempts per question.
- **`build_train_v2.py` → `ft_data_v2/`:**
  - v1's own pairs
  - time-period, rate, anti-join and DuckDB-date pairs
  - 150 fix-the-error examples in the app's retry format (`remediation_prompt` with a real DuckDB error)
  - 100 public pairs reused from `ft_data/` (`N_PUBLIC=0` for none)

  Its leakage guard also covers the held-out questions.
- **`run_ft.sh` settings** (environment variables): `MODEL_ID`, `DATA_DIR`, `OUT_DIR`, `LEARNING_RATE`,
  `EPOCHS`, `SAVES_PER_EPOCH`, `LAYER_CANDIDATES`, `EVAL_MLX_GB`, `MAX_SEQ`. Run without them, it repeats
  the Qwen3.8-9B run.

```bash
MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit DATA_DIR=eval/ft_data_v2 OUT_DIR=/tmp/ft4b \
  LEARNING_RATE=2e-5 EPOCHS=2 SAVES_PER_EPOCH=2 LAYER_CANDIDATES="16 8 4" EVAL_MLX_GB=6 MAX_SEQ=1280 \
  zsh eval/run_ft.sh
```

Results are in `results_macmini/qwen3_4b_ft/README.md`. No checkpoint was a reliable improvement, so
Qwen3-4B stays unchanged.

## Second held-out set, training data v3 and repeated tests (Qwen3-4B, 2026-12-02)

- **`heldout2_questions.py`:** 30 more held-out questions, written before the v3 data and never trained on.
  They cover window functions, rates with a filtered denominator, "A but not B", dates and days of the week,
  one-to-many joins that double count when summed, and a few time periods. `compare_models.py` runs them by
  default (`METALSQL_EVAL_HELDOUT2=0` skips them), so a test run grades 70 questions plus the 33 examples.
- **`build_train_v3.py` → `ft_data_v3/`** (671 train, 60 validation): v2's data rebuilt with the app's
  current prompt (category values and text-date notes since PR #8), plus window-function, filtered-rate,
  "A but not B", date and aggregate-before-join pairs, and time-breakdown retry examples. The leakage guard
  also covers held-out 2 and rejects pairs sharing half their words with a test question (0.6 before).
- **`run_ft.sh`:** `EVAL_REPEATS=<n>` tests each checkpoint n times and writes `summary.txt` with
  `summarize_repeats.py`; `EVAL_CKPTS="2 4"` tests only those checkpoints; `SEED=<n>` sets the training seed
  (default 7), to check whether a result repeats with a different example order and LoRA start.
- **`summarize_repeats.py <dir> --baseline <dir>`** compares against checkpoint 0 results from another
  directory, e.g. the untrained model re-tested on newer code.
- **Adapters are loaded unfused** through the app's `ADAPTER` setting, so test results are what the app serves.

```bash
MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit DATA_DIR=eval/ft_data_v3 OUT_DIR=/tmp/ft4b_v3 \
  LEARNING_RATE=2e-5 EPOCHS=2 SAVES_PER_EPOCH=2 LAYER_CANDIDATES="16 8 4" EVAL_MLX_GB=6 MAX_SEQ=1536 \
  EVAL_REPEATS=3 zsh eval/run_ft.sh
```

Results are in `results_macmini/qwen3_4b_ft_v3/README.md`: the lr 2e-5 run's last checkpoint scored 60.3 of
70 against 52.7 for the untrained model, with all 33 examples still correct. Repeating that run with seeds
11, 23 and 42 (2026-12-03) gave +4.3 to +7.3 at the same checkpoint, but each repeat broke one example.

## Third blind held-out set, v4/v5 data and YAML training configs (Qwen3-4B, 2026-12-03/04)

- **`heldout3_questions.py`:** 30 additional blind questions written before `build_train_v4.py` and never
  inspected when authoring v4 or v5 training data. `compare_models.py` runs them by default
  (`METALSQL_EVAL_HELDOUT3=0` skips them), bringing a full test pass to **100 graded questions** (`hard 10 +
  heldout 30 + heldout2 30 + heldout3 30`) plus the 33 examples.
- **`build_train_v4.py` → `ft_data_v4/`** (731 train, 66 validation): de-biases `"share"` templates, adds
  weighted averages / measure ratios, first/last-event entity CTEs, pre-aggregated 1:N join CTEs,
  contrastive `date_diff` / filtered-denominator pairs, simple top-N & weekday/weekend anchors, and a 6th
  repair class (`ungrouped window aggregate`, 180 total repairs). Guarded against all 133 test questions.
- **`build_train_v5.py` → `ft_data_v5/`** (748 train, 68 validation): adds further dev-70 fixes (`late
  date_diff`, concise rates, entity-ID `EXCEPT`, per-invoice unpaid balance); trailed `ft_data_v4` and
  regressed on *"Outstanding balance by customer"*.
- **`run_ft.sh` YAML options:** `GRAD_ACCUM`, `OPTIMIZER`, `WEIGHT_DECAY`, `LR_SCHEDULE` (e.g.
  `cosine_decay`), `WARMUP_RATIO`, `LR_MIN_RATIO`, `LORA_RANK`, `LORA_SCALE`, and `LORA_DROPOUT`. Writes
  `lora_config.yaml` with warmup/decay computed in optimizer updates and aligns checkpoint saves to update
  boundaries.

```bash
MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit DATA_DIR=eval/ft_data_v4 OUT_DIR=/tmp/ft4b_v4 \
  LEARNING_RATE=4e-5 EPOCHS=2 SAVES_PER_EPOCH=2 GRAD_ACCUM=2 OPTIMIZER=adamw WEIGHT_DECAY=0.01 \
  LR_SCHEDULE=cosine_decay LORA_RANK=16 LORA_SCALE=32.0 LORA_DROPOUT=0.05 \
  LAYER_CANDIDATES="24 16" EVAL_MLX_GB=6 MAX_SEQ=1536 EVAL_REPEATS=3 SEED=11 zsh eval/run_ft.sh
```

Results are in `results_macmini/qwen3_4b_ft_v4/README.md` and `results_macmini/qwen3_4b_ft_v5/README.md`:
two independent seeds of the `ft_data_v4` `rank=16` / 24-layer recipe scored **83.0/100** (seed 11, ckpt 4;
**19.0/30** on blind `heldout3`, 10/10 hard, 33/33 examples) and **82.7/100** (seed 7, ckpt 3; **65.0/70**
orig70, **17.7/30** `heldout3`, 33/33 examples) against **64.7/100** untrained and **76.7/100** for v3.

## Stronger 7B–14B base models and Qwen2.5-Coder-14B LoRA (2026-12-04)

Four untrained 7B–14B 4-bit MLX models were benchmarked on the full 133-question suite (`100` graded + `33`
examples) on the 32 GB Mac mini with a 12 GB MLX limit:

- **`mlx-community/Qwen2.5-Coder-14B-Instruct-4bit`** won at **77/100** (3-repeat mean **78.0/100**, `20.3/30`
  blind `heldout3`, `33/33` examples, `8.40 GB` peak MLX), ahead of `Qwen2.5-Coder-7B-Instruct-4bit`
  (**74/100**, 31/33 ex), `Qwen3-14B-4bit` (**72/100**, 30/33 ex), and `Qwen3-8B-4bit` (**60/100**, 33/33 ex).
- Fine-tuning `Qwen2.5-Coder-14B-Instruct-4bit` on `eval/ft_data_v4` with the same `rank=16` / 24-layer /
  `grad_accum=2` cosine-decay recipe (`lr=2.5e-5`, 2 epochs) reached **96.0/100** on seed 11 `ckpt4`
  (`96, 96, 96` — **perfect 70.0/70** on `orig70`, **26.0/30** on strictly blind `heldout3`, **33/33**
  examples, **`1.01` avg attempts**, `5.48 s/Q`, `8.85 GB` peak MLX) and **94.7/100** on seed 7 `ckpt4`
  (`70.0/70` `orig70`, `24.7/30` blind `heldout3`, `33/33` examples, `1.03` attempts).

Full tables, per-checkpoint breakdowns, and reproduction commands are in
`results_macmini/stronger_base/README.md`.
