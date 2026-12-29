#!/usr/bin/env bash
# One GPU run (4-bit QLoRA): train, audit on the held-out set, perplexity.
# Usage: scripts/run_gpu.sh <bandit> <seed> <model> <tag> [extra train.py options...]
# Env: STEPS (default 150, as in the CPU runs), BATCH (audit batch size, default 8), OUT (default outputs).
# Writes $OUT/lora_<tag>_<bandit>_s<seed>, $OUT/after_<tag>_<bandit>_s<seed>.json and
# $OUT/ppl_after_<tag>_<bandit>_s<seed>.json. A step whose output already exists is skipped,
# so after a disconnect the same command resumes where it stopped.
set -euo pipefail
export PYTHONUNBUFFERED=1
B=$1; S=$2; M=$3; T=$4
R=${B}_s${S}; O=${OUT:-outputs}; STEPS=${STEPS:-150}; BATCH=${BATCH:-8}
mkdir -p "$O"
if [ ! -f "$O/lora_${T}_${R}/train_log.json" ]; then
  echo "[$(date +%H:%M)] training $R ($STEPS steps)"
  python scripts/train.py --data data/train.json --model "$M" --retain data/retain.txt \
    --steps "$STEPS" --log-every 5 --bandit "$B" --seed "$S" --out "$O/lora_${T}_${R}" "${@:5}" \
    2>&1 | tee "$O/train_${T}_${R}.log" | grep -E --line-buffered '"step": [0-9]*[05],|trainable|Error|error' || true
  [ -f "$O/lora_${T}_${R}/train_log.json" ] || { echo "training failed, see $O/train_${T}_${R}.log"; exit 1; }
fi
if [ ! -f "$O/after_${T}_${R}.json" ]; then
  echo "[$(date +%H:%M)] auditing $R"
  python scripts/audit.py --data data/test.json --model "$M" --adapter "$O/lora_${T}_${R}" \
    --batch-size "$BATCH" --out "$O/after_${T}_${R}.json" 2>&1 | tee "$O/after_${T}_${R}.log" \
    | grep --line-buffered "scored" || true
  [ -f "$O/after_${T}_${R}.json" ] || { tail -20 "$O/after_${T}_${R}.log"; exit 1; }
fi
if [ ! -f "$O/ppl_after_${T}_${R}.json" ]; then
  echo "[$(date +%H:%M)] perplexity $R"
  python scripts/capability.py --model "$M" --adapter "$O/lora_${T}_${R}" \
    --out "$O/ppl_after_${T}_${R}.json" > "$O/ppl_${T}_${R}.log" 2>&1 || { tail -20 "$O/ppl_${T}_${R}.log"; exit 1; }
fi
echo "[$(date +%H:%M)] done $R"
