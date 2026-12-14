#!/bin/bash
# Speed and memory test for training on this Mac. Takes ~5-10 minutes. Uses random images, no data.
# Run from anywhere:  bash scripts/train/bench.sh
# Each setting runs on its own, one after another; peak memory comes from /usr/bin/time.
cd "$(dirname "$0")/../.." || exit 1
OUT=logs/bench.txt; mkdir -p logs; : > "$OUT"
for setting in "1 16" "4 16" "8 16" "8 32"; do
  set -- $setting; TH=$1; B=$2
  echo "== threads=$TH batch=$B ==" | tee -a "$OUT"
  OMP_NUM_THREADS=$TH /usr/bin/time -l .venv/bin/python scripts/train/bench_step.py "$TH" "$B" 2> logs/bench_time.tmp | tee -a "$OUT"
  awk '/maximum resident set size/ {printf "  peak memory: %.1f GB\n", $1/1024/1024/1024}' logs/bench_time.tmp | tee -a "$OUT"
  grep -iE "error|killed" logs/bench_time.tmp | tail -3 | tee -a "$OUT"
done
rm -f logs/bench_time.tmp
echo; echo "Summary (also in $OUT):"; grep -E "RESULT|peak memory" "$OUT"
