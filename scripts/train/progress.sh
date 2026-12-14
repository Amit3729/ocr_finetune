#!/bin/bash
# Show progress of a running (or finished) training run, from a second terminal.
# Usage:  bash scripts/train/progress.sh          one look
#         bash scripts/train/progress.sh --watch  refresh every 10 s (Ctrl+C to leave; training keeps going)
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/mac_test.log; RES=logs/mac_test_res.log

show() {
  echo "=== $(date +%T) ==="
  if pgrep -f "tools/train.py" >/dev/null; then echo "Status: RUNNING"; else echo "Status: not running"; fi
  head -1 "$RES" 2>/dev/null
  echo "--- last steps"
  grep "epoch: \[" "$LOG" | tail -3 | sed -E 's/.*(epoch: \[[0-9/]+\]), (global_step: [0-9]+).* acc: ([0-9.]+).* loss: ([0-9.]+).*avg_batch_cost: ([0-9.]+) s.*ips: ([0-9.]+).*eta: ([0-9:]+).*/\1  \2  loss \4  acc \3  \5 s\/step  \6 img\/s  time left \7/'
  echo "--- val checks"
  grep -E "cur metric|best metric" "$LOG" | tail -2 | sed 's/.*ppocr INFO: //'
  echo "--- resources (last)"
  tail -1 "$RES"
  grep -E "Traceback|Error" "$LOG" | tail -3
}

if [ "$1" = "--watch" ]; then
  while true; do clear; show; sleep 10; done
else
  show
fi
