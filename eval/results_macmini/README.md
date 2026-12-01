# Qwen3.8-9B LoRA fine-tune results

`keXjos/Qwen3.8-9B-mlx-4Bit`, LoRA on the last 8 layers, learning rate 1e-4, batch size 1, 458 steps per
epoch (`eval/run_ft.sh`). Each epoch was tested on the 43 questions (10 hard + 33 examples) and graded
with `eval/grade.py`; `grade.txt` has the per-question detail.

## Round 1: epochs 0–3

| Model | Hard | Examples | Total | Validation loss |
| --- | --- | --- | --- | --- |
| Qwen3-4B (live model, `eval/qwen3_4b.json`) | 6/10 | 33/33 | **39/43** | n/a |
| Qwen3.8-9B, no training (epoch 0) | 6/10 | 31/33 | 37/43 | 0.935 |
| Epoch 1 | 0/10 | 26/33 | 26/43 | **0.113** |
| Epoch 2 | 6/10 | 30/33 | 36/43 | 0.146 |
| Epoch 3 | 4/10 | 27/33 | 31/43 | 0.181 |

No epoch beats Qwen3-4B or the untrained 9B model. Validation loss rises after epoch 1 while training
loss keeps falling (about 0.03–0.05 by epoch 3), so the adapter overfits the training set. Epoch 1, despite
the lowest validation loss, invents column names (for example `orders.customer_name`), which suggests it
learned table layouts from the training examples rather than reading the schema in the prompt.

## Round 2: epochs 4–6

Continued from the epoch 3 adapter with the same settings (`--resume-adapter-file`, 3 × 458 steps).
`grade_all.txt` grades all seven epochs together.

| Model | Hard | Examples | Total | Validation loss |
| --- | --- | --- | --- | --- |
| Epoch 4 | 3/10 | 29/33 | 32/43 | 0.119 |
| Epoch 5 | 6/10 | 24/33 | 30/43 | 0.172 |
| Epoch 6 | 3/10 | 23/33 | 26/43 | 0.172 |

The extra epochs don't help: the best fine-tuned result over all six epochs is epoch 2 (36/43), still below
the untrained 9B model (37/43) and Qwen3-4B (39/43). Validation loss here was measured at the start of
round 2 as 0.110, not 0.181 as at the end of round 1, so its absolute values vary with the sampled
validation batches; the test scores are the reliable comparison.

## Conclusion

LoRA fine-tuning on this training set makes Qwen3.8-9B worse at the 43 questions, from the first
epoch on. Qwen3-4B stays the live model.
