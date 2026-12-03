# Qwen3-4B LoRA fine-tune v5 results (Round +2, 2026-12-04)

Round +2 tested `eval/ft_data_v5/` (748 train / 68 valid, built by `eval/build_train_v5.py`) using the Round +1A architecture (`rank=16`, `scale=32.0`, 24 layers, `grad_accumulation_steps=2`, `AdamW`, `cosine_decay`) with slightly gentler regularization (`lr=3.5e-5`, `weight_decay=0.02`, `dropout=0.08`) targeting the 5 remaining dev-70 failures of Round +1A while keeping `heldout3` strictly blind.

## Results (Seed 7, 3 repeats × 133 Qs)

| Checkpoint | Graded (/100) | Mean | vs Base (64.7) | Orig 70 (`h/ho/ho2`) | Blind `ho3` (/30) | Examples (hand-checked) | Attempts |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| 1 | 60, 58, 59 | 59.0 | −5.7 | 50.0 (`8.0/23.0/19.0`) | 9.0 | ✗ 28/33 | 1.28 |
| 2 | 69, 68, 69 | 68.7 | +4.0 | 54.3 (`8.0/25.0/21.3`) | 14.3 | ✗ 32/33 | 1.24 |
| 3 | 80, 80, 79 | 79.7 | +15.0 | 62.7 (`9.0/28.7/25.0`) | 17.0 | ✗ 31/33 | 1.19 |
| **4** | **79, 79, 80** | **79.3** | **+14.7** | **62.0 (`9.0/28.0/25.0`)** | **17.3** | **✗ 32/33** (*Outstanding balance*) | **1.17** |

## Conclusion

`ft_data_v5` beat the v3 champion (`76.7/100`, `15.0/30` `heldout3`) by `+2.7` overall and `+2.3` on blind `heldout3`, but trailed `ft_data_v4` (`r1a_accum2_r16_lr4e5`: **82.7/100**, 33/33 examples) and re-introduced the invoice-level `GROUP BY i.customer, i.amount` regression on *"Outstanding balance by customer"* (likely triggered by the new per-invoice remaining-balance pairs in `build_train_v5.py`). Round +3 therefore confirmed the winning `ft_data_v4` recipe instead; see `../qwen3_4b_ft_v4/README.md` for the full comparison.
