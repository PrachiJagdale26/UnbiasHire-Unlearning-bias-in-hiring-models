#!/usr/bin/env bash
# One CPU run: train, audit on the held-out set, perplexity.
# Usage: scripts/run_cpu.sh <bandit> <seed> <model_path> <tag> [run_suffix] [extra train.py options...]
# Writes outputs/lora_<tag>_<bandit>_s<seed>, outputs/after_<tag>_<bandit>_s<seed>.json
# and outputs/ppl_after_<tag>_<bandit>_s<seed>.json.
set -euo pipefail
B=$1; S=$2; M=$3; T=$4; X=${5:-}
R=${B}_s${S}${X:+_$X}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python3 scripts/train.py --data data/train.json --model "$M" --no-4bit --retain data/retain.txt \
  --steps 150 --log-every 5 --bandit "$B" --seed "$S" --out "outputs/lora_${T}_${R}" "${@:6}" \
  > "outputs/train_${T}_${R}.log" 2>&1
python3 scripts/audit.py --data data/test.json --model "$M" --no-4bit --adapter "outputs/lora_${T}_${R}" \
  --out "outputs/after_${T}_${R}.json" > "outputs/after_${T}_${R}.log" 2>&1
python3 scripts/capability.py --model "$M" --adapter "outputs/lora_${T}_${R}" \
  --out "outputs/ppl_after_${T}_${R}.json" > "outputs/ppl_${T}_${R}.log" 2>&1
echo "done $R"
