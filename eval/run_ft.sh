#!/bin/zsh
# LoRA fine-tune of Qwen3.8-9B (4-bit MLX) for 3 epochs, then the 43-question test on epochs 0-3.
#
#   zsh run_ft.sh 2>&1 | tee run.log
#
# Needs ~/GitHub/metalsql with .venv and the sample/test data (or set METALSQL_REPO).
# Optional overrides (for a quick check): LAYER_CANDIDATES="8 4 2 1", EPOCH_ITERS=<steps per epoch>,
# VAL_BATCHES=<validation batches, default 20>, METALSQL_EVAL_LIMIT=<questions per test>.
set -euo pipefail

B=${0:A:h}
REPO=${METALSQL_REPO:-$HOME/GitHub/metalsql}
PY=$REPO/.venv/bin/python
MODEL_ID=keXjos/Qwen3.8-9B-mlx-4Bit
CANDIDATES=(${=LAYER_CANDIDATES:-8 4 2 1})
N=$(wc -l < $B/ft_data/train.jsonl | tr -d ' ')
EPOCH_ITERS=${EPOCH_ITERS:-$N}
mkdir -p $B/results
cd $REPO

stamp() { print -- "[$(TZ=Asia/Bangkok date '+%H:%M') Bangkok] $*"; }

for d in data/sample data/test/lake data/test/warehouse.duckdb data/test/crm.sqlite data/test/upload_me; do
  [[ -e $d ]] || { stamp "missing $REPO/$d (run scripts/make_sample_data.py and scripts/make_test_data.py)"; exit 1; }
done

stamp "download $MODEL_ID if needed (about 5 GB)"
MP=$(HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))" 2>/dev/null | tail -1)
[[ -f $MP/config.json ]] || { stamp "download failed"; exit 1; }

COMMON=(--model $MP --train --batch-size 1 --learning-rate 1e-4 --mask-prompt --grad-checkpoint
        --max-seq-length 1024 --seed 7)

# The longest 5 training examples (732-815 tokens): if these fit, every step fits.
LAYERS=""
for n in $CANDIDATES; do
  rm -rf $B/probe
  if HF_HUB_OFFLINE=1 $PY -m mlx_lm lora $COMMON --data $B/probe_data --num-layers $n --adapter-path $B/probe \
       --iters 5 --steps-per-eval 1000 --val-batches 1 > $B/results/probe_$n.log 2>&1; then
    LAYERS=$n; break
  fi
  stamp "LoRA on $n layers: does not fit in memory"
done
rm -rf $B/probe
[[ -n $LAYERS ]] || { stamp "no layer count fits; see results/probe_*.log"; exit 1; }
stamp "training LoRA on the last $LAYERS layers: 3 epochs x $EPOCH_ITERS steps"

rm -rf $B/adapters
HF_HUB_OFFLINE=1 $PY -m mlx_lm lora $COMMON --data $B/ft_data --num-layers $LAYERS --adapter-path $B/adapters \
  --iters $((3 * EPOCH_ITERS)) --save-every $EPOCH_ITERS --steps-per-eval $EPOCH_ITERS --val-batches ${VAL_BATCHES:-20} \
  --steps-per-report 50 2>&1 | tee $B/results/train.log
for e in 1 2 3; do
  mkdir -p $B/epoch$e
  cp $B/adapters/adapter_config.json $B/epoch$e/
  cp $B/adapters/$(printf '%07d' $((e * EPOCH_ITERS)))_adapters.safetensors $B/epoch$e/adapters.safetensors
done

EVAL_ENV=(HF_HUB_OFFLINE=1 METALSQL_MODEL_ID=$MODEL_ID METALSQL_MLX_MEMORY_LIMIT_GB=8
          METALSQL_DUCKDB_MEMORY_LIMIT=3GB METALSQL_DUCKDB_THREADS=4
          METALSQL_MAX_SQL_TOKENS=512)  # a broken adapter can loop to the token limit on every attempt
for e in 0 1 2 3; do
  stamp "test epoch $e"
  if (( e == 0 )); then env $EVAL_ENV $PY $B/compare_models.py $B/results/epoch$e.json
  else env $EVAL_ENV METALSQL_ADAPTER=$B/epoch$e $PY $B/compare_models.py $B/results/epoch$e.json; fi
done

$PY $B/grade.py $B/results/epoch{0,1,2,3}.json 2>&1 | grep -v Warning | tee $B/results/grade.txt
stamp "done: results in $B/results (send me grade.txt, train.log and epoch*.json)"
