#!/bin/zsh
# LoRA fine-tune of an MLX model, then the test (examples, hard and held-out questions) on each checkpoint.
# Defaults reproduce the Qwen3.8-9B run: 3 epochs, lr 1e-4, one checkpoint per epoch, ft_data/.
#
#   zsh run_ft.sh 2>&1 | tee run.log
#
# Needs ~/GitHub/metalsql with .venv and the sample/test data (or set METALSQL_REPO).
# Settings (environment variables):
#   MODEL_ID          default keXjos/Qwen3.8-9B-mlx-4Bit
#   DATA_DIR          training data with train.jsonl and valid.jsonl, default <this dir>/ft_data
#   OUT_DIR           where results/, adapters/ and checkpoints go, default <this dir>
#   LEARNING_RATE     default 1e-4
#   EPOCHS            default 3
#   SAVES_PER_EPOCH   checkpoints per epoch, default 1 (names epochN); more gives ckptN
#   LAYER_CANDIDATES  LoRA layer counts to try, largest first, default "8 4 2 1"
#   EVAL_MLX_GB       MLX memory limit while testing, default 8
#   MAX_SEQ           longest training example in tokens, default 1024
#   SEED              training seed (example order, LoRA init), default 7
#   GRAD_ACCUM        gradient accumulation steps, default 1
#   OPTIMIZER         adam | adamw | sgd | muon | adafactor, default adam
#   WEIGHT_DECAY      weight decay for optimizer_config.<optimizer>, default 0.0
#   LR_SCHEDULE       optional mlx scheduler name (e.g. cosine_decay), default "" (constant LR)
#   WARMUP_RATIO      fraction of optimizer updates for linear warmup when LR_SCHEDULE is set, default 0.1
#   LR_MIN_RATIO      final LR / LEARNING_RATE for cosine_decay, default 0.1
#   LORA_RANK         LoRA rank, default 8
#   LORA_SCALE        LoRA alpha/rank scale, default 20.0
#   LORA_DROPOUT      LoRA dropout, default 0.0
#   EVAL_REPEATS      test runs per checkpoint, default 1; more writes <ckpt>_r<n>.json and a summary.txt
#   EVAL_CKPTS        checkpoints to test, default all ("0 1 2 ..."; 0 is the untrained model)
# Quick pipeline check: EPOCH_ITERS=<steps per epoch>, VAL_BATCHES=<default 20>, METALSQL_EVAL_LIMIT=<questions>.
set -euo pipefail

B=${0:A:h}
REPO=${METALSQL_REPO:-$HOME/GitHub/metalsql}
PY=$REPO/.venv/bin/python
MODEL_ID=${MODEL_ID:-keXjos/Qwen3.8-9B-mlx-4Bit}
DATA=${DATA_DIR:-$B/ft_data}
OUT=${OUT_DIR:-$B}
LR=${LEARNING_RATE:-1e-4}
EPOCHS=${EPOCHS:-3}
SAVES=${SAVES_PER_EPOCH:-1}
GRAD_ACCUM=${GRAD_ACCUM:-1}
OPTIMIZER=${OPTIMIZER:-adam}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LR_SCHEDULE=${LR_SCHEDULE:-}
WARMUP_RATIO=${WARMUP_RATIO:-0.1}
LR_MIN_RATIO=${LR_MIN_RATIO:-0.1}
LORA_RANK=${LORA_RANK:-8}
LORA_SCALE=${LORA_SCALE:-20.0}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}
CANDIDATES=(${=LAYER_CANDIDATES:-8 4 2 1})
N=$(wc -l < $DATA/train.jsonl | tr -d ' ')
EPOCH_ITERS=${EPOCH_ITERS:-$N}
SAVE_EVERY=$((EPOCH_ITERS / SAVES))
if (( GRAD_ACCUM > 1 )); then
  # Align checkpoint saves to optimizer update boundaries (it % GRAD_ACCUM == 0).
  SAVE_EVERY=$(( ((SAVE_EVERY + GRAD_ACCUM / 2) / GRAD_ACCUM) * GRAD_ACCUM ))
  (( SAVE_EVERY >= GRAD_ACCUM )) || SAVE_EVERY=$GRAD_ACCUM
fi
N_CKPT=$((EPOCHS * SAVES))
TOTAL_ITERS=$((N_CKPT * SAVE_EVERY))
(( SAVES == 1 )) && NAME=epoch || NAME=ckpt
DATA=${DATA:A}; OUT=${OUT:A}
mkdir -p $OUT/results
cd $REPO

stamp() { print -- "[$(TZ=Asia/Bangkok date '+%H:%M') Bangkok] $*"; }

for d in data/sample data/test/lake data/test/warehouse.duckdb data/test/crm.sqlite data/test/upload_me; do
  [[ -e $d ]] || { stamp "missing $REPO/$d (run scripts/make_sample_data.py and scripts/make_test_data.py)"; exit 1; }
done

# Use the cached copy if there is one (the same files the app runs); download only if missing.
find_model() { $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))" 2>/dev/null | tail -1; }
MP=$(HF_HUB_OFFLINE=1 find_model || true)
if [[ ! -f $MP/config.json ]]; then
  stamp "download $MODEL_ID"
  MP=$(HF_HUB_OFFLINE=0 find_model || true)
fi
[[ -f $MP/config.json ]] || { stamp "download failed"; exit 1; }

# Write YAML configs so lora_parameters, optimizer_config, and lr_schedule are always explicit & recorded.
$PY - "$OUT/lora_config.yaml" "$OUT/probe_config.yaml" <<PYEOF
import sys, yaml

train_cfg_path, probe_cfg_path = sys.argv[1], sys.argv[2]
lr = float("${LR}")
grad_accum = int("${GRAD_ACCUM}")
total_iters = int("${TOTAL_ITERS}")
total_updates = max(1, total_iters // grad_accum)
optimizer = "${OPTIMIZER}".lower()
weight_decay = float("${WEIGHT_DECAY}")
lr_schedule_name = "${LR_SCHEDULE}".strip()
warmup_ratio = float("${WARMUP_RATIO}")
lr_min_ratio = float("${LR_MIN_RATIO}")

base = {
    "model": "${MP}",
    "train": True,
    "fine_tune_type": "lora",
    "batch_size": 1,
    "learning_rate": lr,
    "mask_prompt": True,
    "grad_checkpoint": True,
    "max_seq_length": int("${MAX_SEQ:-1024}"),
    "seed": int("${SEED:-7}"),
    "optimizer": optimizer,
    "optimizer_config": {optimizer: {"weight_decay": weight_decay}} if weight_decay > 0 else {optimizer: {}},
    "lora_parameters": {
        "rank": int("${LORA_RANK}"),
        "scale": float("${LORA_SCALE}"),
        "dropout": float("${LORA_DROPOUT}"),
    },
}

probe = dict(base)
probe["grad_accumulation_steps"] = 1
with open(probe_cfg_path, "w") as f:
    yaml.safe_dump(probe, f, sort_keys=False)

train = dict(base)
train["grad_accumulation_steps"] = grad_accum
if lr_schedule_name:
    warmup = int(round(total_updates * warmup_ratio)) if total_updates >= 4 else 0
    warmup = min(warmup, max(0, total_updates - 1))
    decay_steps = max(1, total_updates - warmup)
    sched = {"name": lr_schedule_name}
    if lr_schedule_name == "cosine_decay":
        sched["arguments"] = [lr, decay_steps, lr * lr_min_ratio]
    else:
        sched["arguments"] = [lr, decay_steps]
    if warmup > 0:
        sched["warmup"] = warmup
        sched["warmup_init"] = min(1e-7, lr * 0.01)
    train["lr_schedule"] = sched

with open(train_cfg_path, "w") as f:
    yaml.safe_dump(train, f, sort_keys=False)
PYEOF
cp "$OUT/lora_config.yaml" "$OUT/results/lora_config.yaml"

# The 5 longest training examples: if these fit, every step fits.
mkdir -p $OUT/probe_data
$PY -c "
rows = sorted(open('$DATA/train.jsonl').read().splitlines(), key=len)[-5:]
open('$OUT/probe_data/train.jsonl', 'w').write('\\n'.join(rows) + '\\n')
open('$OUT/probe_data/valid.jsonl', 'w').write(rows[-1] + '\\n')"
LAYERS=""
for n in $CANDIDATES; do
  rm -rf $OUT/probe
  if HF_HUB_OFFLINE=1 $PY -m mlx_lm lora -c "$OUT/probe_config.yaml" --data "$OUT/probe_data" \
       --num-layers "$n" --adapter-path "$OUT/probe" --iters 5 --steps-per-eval 1000 \
       --val-batches 1 > "$OUT/results/probe_$n.log" 2>&1; then
    LAYERS=$n; break
  fi
  stamp "LoRA on $n layers: does not fit in memory"
done
rm -rf $OUT/probe "$OUT/probe_config.yaml"
[[ -n $LAYERS ]] || { stamp "no layer count fits; see results/probe_*.log"; exit 1; }
stamp "training $MODEL_ID, LoRA on the last $LAYERS layers (rank=$LORA_RANK scale=$LORA_SCALE drop=$LORA_DROPOUT), opt=$OPTIMIZER wd=$WEIGHT_DECAY lr=$LR sched=${LR_SCHEDULE:-constant} accum=$GRAD_ACCUM: $TOTAL_ITERS iters ($((TOTAL_ITERS / GRAD_ACCUM)) updates), $N_CKPT checkpoints"

rm -rf $OUT/adapters
HF_HUB_OFFLINE=1 $PY -m mlx_lm lora -c "$OUT/lora_config.yaml" --data "$DATA" --num-layers "$LAYERS" \
  --adapter-path "$OUT/adapters" --iters "$TOTAL_ITERS" --save-every "$SAVE_EVERY" \
  --steps-per-eval "$SAVE_EVERY" --val-batches "${VAL_BATCHES:-20}" \
  --steps-per-report 50 2>&1 | tee "$OUT/results/train.log"
for k in $(seq 1 $N_CKPT); do
  mkdir -p "$OUT/$NAME$k"
  cp "$OUT/adapters/adapter_config.json" "$OUT/$NAME$k/"
  cp "$OUT/adapters/$(printf '%07d' $((k * SAVE_EVERY)))_adapters.safetensors" "$OUT/$NAME$k/adapters.safetensors"
done

EVAL_ENV=(HF_HUB_OFFLINE=1 METALSQL_MODEL_ID=$MODEL_ID METALSQL_MLX_MEMORY_LIMIT_GB=${EVAL_MLX_GB:-8}
          METALSQL_DUCKDB_MEMORY_LIMIT=3GB METALSQL_DUCKDB_THREADS=4
          METALSQL_EVAL_HELDOUT=${METALSQL_EVAL_HELDOUT:-1}
          METALSQL_EVAL_HELDOUT2=${METALSQL_EVAL_HELDOUT2:-1}
          METALSQL_EVAL_HELDOUT3=${METALSQL_EVAL_HELDOUT3:-1}
          METALSQL_MAX_SQL_TOKENS=512)  # a broken adapter can loop to the token limit on every attempt
REPEATS=${EVAL_REPEATS:-1}
CKPTS=(${=EVAL_CKPTS:-$(seq 0 $N_CKPT)})
# Retries sample at a rising temperature, so the same checkpoint scores differently from run to run.
result() { (( REPEATS == 1 )) && print "$OUT/results/$NAME$1.json" || print "$OUT/results/$NAME$1_r$2.json"; }
for r in $(seq 1 $REPEATS); do
  for k in $CKPTS; do
    stamp "test $NAME $k (run $r of $REPEATS)"
    if (( k == 0 )); then env $EVAL_ENV $PY $B/compare_models.py $(result $k $r)
    else env $EVAL_ENV METALSQL_ADAPTER="$OUT/$NAME$k" $PY $B/compare_models.py $(result $k $r); fi
  done
done

$PY $B/grade.py $(for k in $CKPTS; do for r in $(seq 1 $REPEATS); do result $k $r; done; done) 2>&1 \
  | grep -v Warning | tee "$OUT/results/grade.txt"
(( REPEATS == 1 )) || $PY $B/summarize_repeats.py "$OUT/results" 2>&1 | grep -v Warning | tee "$OUT/results/summary.txt"
stamp "done: results in $OUT/results (grade.txt, train.log and $NAME*.json)"
