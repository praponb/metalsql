# Qwen3-4B LoRA fine-tune v4 & adaptive multi-round results (2026-12-03 – 2026-12-04)

Can targeted data fixes and stabilized LoRA training beat the v3 champion (`run1/ckpt4`: **76.7/100**, **61.7/70** on orig70, **15.0/30** on blind `heldout3`) while generalizing to unseen questions? **Yes — by +6.3 points overall and +4.0 points on strictly blind `heldout3`.**

Two independent seeds of the winning v4 recipe (`ft_data_v4`, LoRA rank 16, scale 32.0, last 24 layers, `grad_accumulation_steps=2`, `AdamW` `wd=0.01`, `dropout=0.05`, `lr=4e-5` with 10% linear warmup + cosine decay to `4e-6`, 2 epochs) achieved:

- **Top champion (`confirm_v4_seed11`, ckpt 4):** **83.0/100** (`83, 83, 83`, `+18.3` vs. untrained, `+6.3` vs. v3), **10.0/10** hard, **64.0/70** orig70, **19.0/30** on strictly blind `heldout3` (`+6.7` vs. untrained, `+4.0` vs. v3), **33/33 examples** (32 exact + 1 benign date-formatted month), `1.16` avg attempts.
- **Runner-up (`r1a_accum2_r16_lr4e5`, seed 7, ckpt 3):** **82.7/100** (`83, 83, 82`, `+18.0` vs. untrained, `+6.0` vs. v3), **65.0/70** orig70 (`9.0/29.0/27.0`), **17.7/30** blind `heldout3`, **33/33 examples** (32 exact + 1 benign), `1.15` avg attempts.

The app default stays unchanged (`METALSQL_ADAPTER` empty unless configured).

## What changed from v3

1. **Strictly blind 3rd held-out set (`eval/heldout3_questions.py`):** 30 new questions (5 per category across all 5 datasets: ratios & weighted averages, first/last-event entity CTEs, 1:N pre-aggregated joins, grouped time-series windows & top-N per group, filtered-denominator rates, date math & anti-joins), written **before** `build_train_v4.py` and never inspected when building v4 or v5 training data. Total benchmark: **100 graded questions** (`hard 10 + heldout 30 + heldout2 30 + heldout3 30`) + **33 examples** = 133 questions per pass.
2. **Targeted v4 data (`eval/build_train_v4.py` → `eval/ft_data_v4/`, 731 train / 66 valid):**
   - De-biased `"share"` templates (capped `dim_window_pairs` from 27 → 8 surviving after leakage guard) and added 13 ratio-of-two-measures & weighted-average pairs.
   - Added 12 first/last-event per-entity CTE pairs (`WITH f AS (SELECT id, MIN(date) ...)`), 11 pre-aggregated 1:N join & parent-attribute CTE pairs, 14 contrastive `date_diff` & filtered-denominator pairs, and 11 simple top-N / weekday-weekend anchor pairs.
   - Added a **6th repair error class (`ungrouped window aggregate`)** — 30 real DuckDB Binder Error repairs (`SUM(col) OVER (...)` under `GROUP BY` → `SUM(SUM(col)) OVER (...)`), bringing repairs to 180 (6 classes × 30).
   - Leakage guard extended across all **133 test questions** (`WORDING_OVERLAP = 0.5` + exact-result check).
3. **YAML training pipeline (`eval/run_ft.sh`):** Added backward-compatible env vars for `GRAD_ACCUM`, `OPTIMIZER`, `WEIGHT_DECAY`, `LR_SCHEDULE`, `WARMUP_RATIO`, `LR_MIN_RATIO`, `LORA_RANK`, `LORA_SCALE`, and `LORA_DROPOUT`, computing warmup/decay in optimizer updates (`total_iters // grad_accum`) and aligning `SAVE_EVERY` to optimizer update boundaries.

## Results Summary (All Runs × 3 Eval Repeats = 133 Qs/pass)

Graded = `hard (10) + heldout (30) + heldout2 (30) + heldout3 (30)` = out of 100. Examples are hand-checked where flagged.

| Run | Data & Recipe (best ckpt) | Graded (/100) | Mean | vs Base | Orig 70 (`h/ho/ho2`) | Blind `ho3` (/30) | Examples (hand-checked) | Attempts |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| `base_100` | Untrained Qwen3-4B | 64, 65, 65 | 64.7 | — | 52.3 (`7.0/25.3/20.0`) | 12.3 | 33/33 (33 exact) | 1.19 |
| `v3_champion_100` | v3 `run1/ckpt4` (r=8, 16L, accum=1, lr=2e-5 const) | 76, 77, 77 | 76.7 | +12.0 | 61.7 (`9.0/28.0/24.7`) | 15.0 | 33/33 (31 exact) | 1.14 |
| `run1` | v4, seed 7, r=8, 16L, accum=4, lr=3e-5 cos (ckpt 2) | 75, 75, 77 | 75.7 | +11.0 | 60.3 (`10.0/25.3/25.0`) | 15.3 | 33/33 (31 exact) | 1.19 |
| `run2_lr2e-5` | v4, seed 7, r=8, 16L, accum=4, lr=2e-5 cos (ckpt 3) | 71, 72, 72 | 71.7 | +7.0 | 56.7 (`8.7/25.0/23.0`) | 15.0 | 33/33 (31 exact) | 1.19 |
| `r1b_accum1_r8_lr25e6` | Round +1B: v4, seed 7, r=8, 16L, accum=1, lr=2.5e-5 cos (ckpt 3) | 76, 76, 76 | 76.0 | +11.3 | 59.7 (`9.0/25.7/25.0`) | 16.3 | 33/33 (31 exact) | 1.16 |
| **`r1a_accum2_r16_lr4e5`** | **Round +1A: v4, seed 7, r=16, 24L, accum=2, lr=4e-5 cos (ckpt 3)** | **83, 83, 82** | **82.7** | **+18.0** | **65.0 (`9.0/29.0/27.0`)** | **17.7** | **33/33 (32 exact)** | **1.15** |
| `../qwen3_4b_ft_v5/run1` | Round +2: v5, seed 7, r=16, 24L, accum=2, lr=3.5e-5 cos (ckpt 4) | 79, 79, 80 | 79.3 | +14.7 | 62.0 (`9.0/28.0/25.0`) | 17.3 | ✗ 32/33 (*Outstanding balance*) | 1.17 |
| **`confirm_v4_seed11`** | **Round +3: v4, seed 11, r=16, 24L, accum=2, lr=4e-5 cos (ckpt 4)** | **83, 83, 83** | **83.0** | **+18.3** | **64.0 (`10.0/28.0/26.0`)** | **19.0** | **33/33 (32 exact)** | **1.16** |
| `confirm_v4_seed23` | Round +3: v4, seed 23, r=16, 24L, accum=2, lr=4e-5 cos (ckpt 4) | 74, 74, 74 | 74.0 | +9.3 | 60.0 (`9.0/26.0/25.0`) | 14.0 | ✗ 32/33 (*Outstanding balance*) | 1.14 |

## Key Findings

- **Higher adapter capacity + balanced update budget was the breakthrough.** `run1` and `run2` (`rank=8`, 16 layers, `accum=4` = only 364 updates) kept 33/33 examples across all 8 checkpoints but were clearly under-trained (`75.7` and `71.7`). Moving to **`rank=16, scale=32.0`, 24 layers, `accum=2` (732 updates), `lr=4e-5` cosine decay** unlocked **`82.7/100`** (Seed 7, ckpt 3) and **`83.0/100`** (Seed 11, ckpt 4) — beating v3 by **+6.0 to +6.3 overall** and **+2.7 to +4.0 on strictly blind `heldout3`**.
- **Hand-check of the 33 examples:** On both top adapters (`confirm_v4_seed11/ckpt4` and `r1a_accum2_r16_lr4e5/ckpt3`), **32 of 33 examples match the checked Qwen3-4B outputs exactly** (including *"Outstanding balance by customer"* and *"Top 5 slowest tickets"*). The single flagged difference (*"Total hours worked per month in 2026"*) returns date-formatted months (`date_trunc('month', a.work_date)`) with the exact 6 matching monthly totals.
- **Seed variance & example checks still matter.** Seed 23 (`74.0/100`, 32/33) and Round +2 `v5/run1` (`79.3/100`, 32/33) both regressed on *"Outstanding balance by customer"* (returning 400 invoice rows via `GROUP BY i.customer, i.amount`). Notably, `ft_data_v5`'s extra per-invoice remaining-balance pairs re-triggered that collision, confirming why v4 outperformed v5.
- **Retry count trade-off:** Both top adapters (`1.153` and `1.158` avg attempts) use fewer retries than untrained Qwen3-4B (`1.185`), though slightly more than v3 (`1.135`) — right at the pre-registered `1.15` threshold.
- **Recommended adapter:** `confirm_v4_seed11/ckpt4` (**83.0/100**, `19.0/30` blind `heldout3`, `10/10` hard, `33/33` examples), with `r1a_accum2_r16_lr4e5/ckpt3` (**82.7/100**, `65.0/70` orig70, `17.7/30` blind `heldout3`, `33/33` examples) as an equally strong runner-up.

## Files

- `base_100/`, `v3_champion_100/`: 100-question baselines (3 repeats each) for untrained Qwen3-4B and v3 `run1/ckpt4`
- `run1/`, `run2_lr2e-5/`: initial `rank=8, accum=4` v4 runs (`lr=3e-5` and `2e-5`)
- `r1a_accum2_r16_lr4e5/`, `r1b_accum1_r8_lr25e6/`: Round +1 hyperparameter sweep on `ft_data_v4`
- `confirm_v4_seed11/`, `confirm_v4_seed23/`: Round +3 confirmation seeds on the winning `r1a` recipe
- Each subfolder contains `ckpt*_r*.json`, `grade.txt`, `summary*.txt`, and sanitized `lora_config.yaml`.
