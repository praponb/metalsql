# Stronger Base Model Benchmark & Qwen2.5-Coder-14B LoRA Fine-Tune (2026-12-04)

Can stepping up from a 4B base model to a 7B–14B 4-bit MLX model — and applying the same `ft_data_v4` LoRA recipe — beat our Qwen3-4B v4 champion (`confirm_v4_seed11/ckpt4`: **83.0/100**, **64.0/70** orig70, **19.0/30** blind `heldout3`, `1.16` attempts)? **Yes — by +13.0 points overall and +7.0 points on strictly blind `heldout3`, hitting a perfect 70/70 on orig70 with near-zero retries.**

Two independent seeds of `mlx-community/Qwen2.5-Coder-14B-Instruct-4bit` fine-tuned on `eval/ft_data_v4` (LoRA rank 16, scale 32.0, last 24 layers, `grad_accumulation_steps=2`, `AdamW` `wd=0.01`, `dropout=0.05`, `lr=2.5e-5` with 10% linear warmup + cosine decay to `2.5e-6`, 2 epochs) achieved:

- **Top champion (`qwen25_coder_14b_seed11`, ckpt 4):** **96.0/100** (`96, 96, 96` — zero variance across 3 runs; `+18.0` vs. untrained 14B, `+13.0` vs. Qwen3-4B v4 champion), **perfect 70.0/70** orig70 (`10.0/10` hard, `30.0/30` heldout, `30.0/30` heldout2), **26.0/30** on strictly blind `heldout3` (`+5.7` vs. untrained 14B, `+7.0` vs. Qwen3-4B v4, `+13.7` vs. untrained 4B), **33/33 examples** (32 exact + 1 benign date-formatted month), **`1.01` avg attempts** (`1.008`, ~1 retry across all 133 questions), **`5.48 s/Q`**, and **`8.85 GB` peak MLX RAM**.
- **Runner-up (`qwen25_coder_14b_seed7`, ckpt 4):** **94.7/100** (`95, 95, 94`; `+16.7` vs. untrained 14B, `+11.7` vs. Qwen3-4B v4), **perfect 70.0/70** orig70 (`10.0/30.0/30.0`), **24.7/30** blind `heldout3`, **33/33 examples** (32 exact + 1 benign), **`1.03` avg attempts**, **`5.70 s/Q`**, and **`8.85 GB` peak MLX RAM**.

## Phase 1: Untrained 7B–14B Candidate Benchmark (133 Qs each, 1 greedy pass)

All 4 candidates were evaluated on the full 133-question suite (`hard 10 + heldout 30 + heldout2 30 + blind heldout3 30 + 33 examples`) on a 32 GB Mac mini with a 12 GB MLX memory limit.

| Model (4-bit MLX) | Graded (/100) | Orig 70 (`h/ho/ho2`) | Blind `ho3` (/30) | Examples (hand-checked) | Attempts | Avg s/Q | Peak MLX |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| **`mlx-community/Qwen2.5-Coder-14B-Instruct-4bit`** | **77** | **58 (`8/26/24`)** | **19** | **33/33 (32 exact)** | **1.14** | **8.28 s** | **8.40 GB** |
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 74 | 54 (`6/26/22`) | 20 | 31/33 (2 differ) | 1.22 | 4.35 s | 4.58 GB |
| `mlx-community/Qwen3-14B-4bit` | 72 | 53 (`7/23/23`) | 19 | 30/33 (3 differ) | 1.22 | 8.48 s | 8.43 GB |
| `mlx-community/Qwen3-8B-4bit` | 60 | 44 (`5/24/15`) | 16 | 33/33 (33 exact) | 1.24 | 4.03 s | 4.97 GB |
| *Ref: Untrained Qwen3-4B (3-run mean)* | *64.7* | *52.3 (`7.0/25.3/20.0`)* | *12.3* | *33/33 (33 exact)* | *1.19* | *—* | *~2.8 GB* |

- **Winner:** `Qwen2.5-Coder-14B-Instruct-4bit` led on graded total (`77/100`), `orig70` (`58/70`), examples (`33/33`, where the single flagged difference — *"Top 5 slowest tickets"* — returns the exact top 5 tickets in descending order), and lowest retry rate (`1.14` attempts).
- **Notable finding on Qwen2.5-Coder vs. Qwen3:** Both `Qwen2.5-Coder` models outperformed their `Qwen3` peers on DuckDB text-to-SQL (`7B: 74 vs. 8B: 60`; `14B: 77 vs. 14B: 72`).

## Phases 2–4: `Qwen2.5-Coder-14B-Instruct-4bit` LoRA Fine-Tuning on `ft_data_v4` (3 Eval Repeats Each)

All checkpoints were evaluated unfused through `SQLAgent` (`METALSQL_ADAPTER`), 3 repeats × 133 questions per checkpoint.

| Run | Checkpoint | Graded (/100) | Mean | vs Base 14B | Orig 70 (`h/ho/ho2`) | Blind `ho3` (/30) | Examples (hand-checked) | Attempts | Avg s/Q | Peak MLX |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| *Ref: Qwen3-4B v4 champ* | *`seed11/ckpt4`* | *83, 83, 83* | *83.0* | *—* | *64.0 (`10/28/26`)* | *19.0* | *33/33 (32 exact)* | *1.16* | *—* | *~3.0 GB* |
| `win_base` | Untrained 14B (`ckpt0`) | 77, 78, 79 | 78.0 | — | 57.7 (`7.7/26.0/24.0`) | 20.3 | 33/33 (32 exact) | 1.14 | 8.22 s | 8.40 GB |
| `qwen25_coder_14b_seed7` | `ckpt2` (1.0 ep) | 84, 85, 86 | 85.0 | +7.0 | 64.3 (`9.0/29.0/26.3`) | 20.7 | 33/33 (32 exact) | 1.07 | — | 8.85 GB |
| `qwen25_coder_14b_seed7` | `ckpt3` (1.5 ep) | 94, 94, 95 | 94.3 | +16.3 | **70.0 (`10/30/30`)** | 24.3 | 33/33 (32 exact) | 1.06 | — | 8.85 GB |
| **`qwen25_coder_14b_seed7`** | **`ckpt4` (2.0 ep)** | **95, 95, 94** | **94.7** | **+16.7** | **70.0 (`10/30/30`)** | **24.7** | **33/33 (32 exact)** | **1.03** | **5.70 s** | **8.85 GB** |
| `qwen25_coder_14b_seed11` | `ckpt2` (1.0 ep) | 84, 85, 83 | 84.0 | +6.0 | 65.0 (`9.3/28.0/27.7`) | 19.0 | ✗ 32/33 (*Outstanding balance*) | 1.10 | — | 8.85 GB |
| `qwen25_coder_14b_seed11` | `ckpt3` (1.5 ep) | 93, 93, 92 | 92.7 | +14.7 | 69.0 (`10/29/30`) | 23.7 | 33/33 (32 exact) | 1.04 | — | 8.85 GB |
| **`qwen25_coder_14b_seed11`** | **`ckpt4` (2.0 ep)** | **96, 96, 96** | **96.0** | **+18.0** | **70.0 (`10/30/30`)** | **26.0** | **33/33 (32 exact)** | **1.01** | **5.48 s** | **8.85 GB** |

## Key Findings

- **Both seeds converged cleanly to perfect `70/70` on `orig70` and `24.7–26.0/30` on strictly blind `heldout3`.** Unlike the 4B runs (where Seed 23 regressed on an example), both Seed 7 and Seed 11 cleared every promotion bar by a wide margin at `ckpt3` and `ckpt4`.
- **Fine-tuning made 14B 33% faster per query (`8.22 s/Q` → `5.48 s/Q`).** Average attempts dropped from `1.14` to **`1.008`** (only 1 retry across all 133 questions on Seed 11 `ckpt4`), and the adapter outputs concise DuckDB SQL without verbose formatting.
- **Hand-check of the 33 examples:** On both `ckpt4` champions, **32 of 33 examples match the checked Qwen3-4B outputs exactly**. The single flagged difference (*"Total hours worked per month in 2026"*) uses `date_trunc('month', a.work_date)` and returns the exact 6 matching monthly totals.
- **Only 4 remaining misses (all on blind `heldout3`, 0 on `orig70`) for Seed 11 `ckpt4`:**
  1. *"For each department, what percentage of its annual budget goes to yearly employee salaries?"* (row granularity mismatch: 29 vs 5 rows)
  2. *"Number of accounts and total open pipeline amount for each country"* (`accounts` count affected by join filtering)
  3. *"Total monthly payroll and total hours worked in the first quarter of 2026, by city"* (`payroll` column mismatch)
  4. *"Of the invoices issued in 2025, what percentage have been paid in full, by customer?"* (only regression vs. untrained 14B: `19` wins vs. `1` loss)
- **Memory footprint:** Peak MLX RAM is **`8.85 GB`** unfused (`8.40 GB` base), which runs comfortably within `METALSQL_MLX_MEMORY_LIMIT_GB=12` on a 32 GB Mac mini.

## Reproduction

```bash
MODEL_ID=mlx-community/Qwen2.5-Coder-14B-Instruct-4bit DATA_DIR=eval/ft_data_v4 \
  OUT_DIR=/tmp/qwen25_coder_14b_seed11 LEARNING_RATE=2.5e-5 EPOCHS=2 SAVES_PER_EPOCH=2 \
  GRAD_ACCUM=2 OPTIMIZER=adamw WEIGHT_DECAY=0.01 LR_SCHEDULE=cosine_decay \
  WARMUP_RATIO=0.10 LR_MIN_RATIO=0.10 LORA_RANK=16 LORA_SCALE=32.0 LORA_DROPOUT=0.05 \
  LAYER_CANDIDATES="24 16" EVAL_MLX_GB=12 MAX_SEQ=1536 EVAL_REPEATS=3 EVAL_CKPTS="2 3 4" \
  SEED=11 zsh eval/run_ft.sh
```

## Files

- `baselines/`: 133-question untrained comparison JSONs for all 4 candidates plus sanitized `comparison.json`
- `win_base/`: 3-repeat untrained baseline for `Qwen2.5-Coder-14B-Instruct-4bit` (`ckpt0_r1..r3.json`, `grade.txt`, `summary.txt`)
- `qwen25_coder_14b_seed7/`, `qwen25_coder_14b_seed11/`: 3-repeat eval JSONs (`ckpt2..4`), `grade.txt`, `summary.txt`, `summary_vs_winbase.txt`, and sanitized `lora_config.yaml`
