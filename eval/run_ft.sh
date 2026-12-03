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
CANDIDATES=(${=LAYER_CANDIDATES:-8 4 2 1})
N=$(wc -l < $DATA/train.jsonl | tr -d ' ')
EPOCH_ITERS=${EPOCH_ITERS:-$N}
SAVE_EVERY=$((EPOCH_ITERS / SAVES))
N_CKPT=$((EPOCHS * SAVES))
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

COMMON=(--model $MP --train --batch-size 1 --learning-rate $LR --mask-prompt --grad-checkpoint
        --max-seq-length ${MAX_SEQ:-1024} --seed ${SEED:-7})

# The 5 longest training examples: if these fit, every step fits.
mkdir -p $OUT/probe_data
$PY -c "
import sys
rows = sorted(open('$DATA/train.jsonl').read().splitlines(), key=len)[-5:]
open('$OUT/probe_data/train.jsonl', 'w').write('\\n'.join(rows) + '\\n')
open('$OUT/probe_data/valid.jsonl', 'w').write(rows[-1] + '\\n')"
LAYERS=""
for n in $CANDIDATES; do
  rm -rf $OUT/probe
  if HF_HUB_OFFLINE=1 $PY -m mlx_lm lora $COMMON --data $OUT/probe_data --num-layers $n --adapter-path $OUT/probe \
       --iters 5 --steps-per-eval 1000 --val-batches 1 > $OUT/results/probe_$n.log 2>&1; then
    LAYERS=$n; break
  fi
  stamp "LoRA on $n layers: does not fit in memory"
done
rm -rf $OUT/probe
[[ -n $LAYERS ]] || { stamp "no layer count fits; see results/probe_*.log"; exit 1; }
stamp "training $MODEL_ID, LoRA on the last $LAYERS layers, lr $LR: $EPOCHS epochs x $EPOCH_ITERS steps, $N_CKPT checkpoints"

rm -rf $OUT/adapters
HF_HUB_OFFLINE=1 $PY -m mlx_lm lora $COMMON --data $DATA --num-layers $LAYERS --adapter-path $OUT/adapters \
  --iters $((N_CKPT * SAVE_EVERY)) --save-every $SAVE_EVERY --steps-per-eval $SAVE_EVERY --val-batches ${VAL_BATCHES:-20} \
  --steps-per-report 50 2>&1 | tee $OUT/results/train.log
for k in $(seq 1 $N_CKPT); do
  mkdir -p $OUT/$NAME$k
  cp $OUT/adapters/adapter_config.json $OUT/$NAME$k/
  cp $OUT/adapters/$(printf '%07d' $((k * SAVE_EVERY)))_adapters.safetensors $OUT/$NAME$k/adapters.safetensors
done

EVAL_ENV=(HF_HUB_OFFLINE=1 METALSQL_MODEL_ID=$MODEL_ID METALSQL_MLX_MEMORY_LIMIT_GB=${EVAL_MLX_GB:-8}
          METALSQL_DUCKDB_MEMORY_LIMIT=3GB METALSQL_DUCKDB_THREADS=4
          METALSQL_MAX_SQL_TOKENS=512)  # a broken adapter can loop to the token limit on every attempt
REPEATS=${EVAL_REPEATS:-1}
CKPTS=(${=EVAL_CKPTS:-$(seq 0 $N_CKPT)})
# Retries sample at a rising temperature, so the same checkpoint scores differently from run to run.
result() { (( REPEATS == 1 )) && print $OUT/results/$NAME$1.json || print $OUT/results/$NAME$1_r$2.json; }
for r in $(seq 1 $REPEATS); do
  for k in $CKPTS; do
    stamp "test $NAME $k (run $r of $REPEATS)"
    if (( k == 0 )); then env $EVAL_ENV $PY $B/compare_models.py $(result $k $r)
    else env $EVAL_ENV METALSQL_ADAPTER=$OUT/$NAME$k $PY $B/compare_models.py $(result $k $r); fi
  done
done

$PY $B/grade.py $(for k in $CKPTS; do for r in $(seq 1 $REPEATS); do result $k $r; done; done) 2>&1 \
  | grep -v Warning | tee $OUT/results/grade.txt
(( REPEATS == 1 )) || $PY $B/summarize_repeats.py $OUT/results 2>&1 | grep -v Warning | tee $OUT/results/summary.txt
stamp "done: results in $OUT/results (grade.txt, train.log and $NAME*.json)"
