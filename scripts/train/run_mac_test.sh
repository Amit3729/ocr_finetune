#!/bin/bash
# Test training run on this Mac, shown live in this terminal.
# ~800 words (400 handwriting + 400 printed), 3 epochs, CPU only. Takes ~20-25 minutes.
#
# Usage:   bash scripts/train/run_mac_test.sh [THREADS] [BATCH]     (default: 8 64)
# Stop:    Ctrl+C  (stops training cleanly and still prints the summary)
#
# Shows every 2 steps: epoch, step, loss, accuracy, images/second, time left.
# Every 30 s: CPU, memory and swap. At the end: summary + estimate for a full run.
# Full logs: logs/mac_test.log (training), logs/mac_test_res.log (resources).
cd "$(dirname "$0")/../.." || exit 1
TH=${1:-8}; B=${2:-64}
LOG=logs/mac_test.log; RES=logs/mac_test_res.log

if pgrep -f "tools/train.py" >/dev/null; then echo "A training job is already running; stop it first:  pkill -f tools/train.py"; exit 1; fi
[ -x .venv/bin/python ] || { echo ".venv missing"; exit 1; }
[ -f rec_data/mac_test_train.txt ] || { echo "rec_data/mac_test_train.txt missing"; exit 1; }
mkdir -p logs; rm -rf output/mac_test
echo "threads=$TH batch=$B start=$(date '+%F %T')" > "$RES"; : > "$LOG"

echo "Training: threads=$TH batch=$B  (Ctrl+C to stop)"
echo "Loading model and data..."

OMP_NUM_THREADS=$TH DISABLE_MODEL_SOURCE_CHECK=True .venv/bin/python PaddleOCR/tools/train.py \
    -c configs/mac_test.yml -o Train.loader.batch_size_per_card=$B Train.sampler.first_bs=$B \
    > "$LOG" 2>&1 &
TP=$!
caffeinate -i -w $TP >/dev/null 2>&1 &            # keep the Mac awake while training
bash scripts/train/monitor.sh $TP "$RES" >/dev/null 2>&1 &

# Live view: readable lines from the training log, plus a resource line every 30 s.
tail -q -n +1 -f "$LOG" "$RES" | awk '
  /epoch: \[/ {
    match($0, /epoch: \[[0-9]+\/[0-9]+\]/); ep = substr($0, RSTART+8, RLENGTH-9)
    match($0, /global_step: [0-9]+/);       st = substr($0, RSTART+13, RLENGTH-13)
    match($0, / loss: [0-9.]+/);            lo = substr($0, RSTART+7, RLENGTH-7)
    match($0, / acc: [0-9.]+/);             ac = substr($0, RSTART+6, RLENGTH-6)
    match($0, /ips: [0-9.]+/);              ip = substr($0, RSTART+5, RLENGTH-5)
    match($0, /avg_batch_cost: [0-9.]+/);   bc = substr($0, RSTART+16, RLENGTH-16)
    match($0, /eta: [0-9:]+/);              et = substr($0, RSTART+5, RLENGTH-5)
    printf "%s  epoch %s  step %-4s loss %6.2f  acc %.3f  %5.1fs/step  %4.1f img/s  time left %s\n",
           substr($2, 1, 8), ep, st, lo, ac, bc, ip, et; fflush(); next }
  /cur metric|best metric/ { sub(/.*ppocr INFO: /, ""); print "  >> val: " $0; fflush(); next }
  /save model in/          { sub(/.*ppocr INFO: /, ""); print "  >> " $0; fflush(); next }
  /Traceback|Error|Killed/ { print "  !! " $0; fflush(); next }
  /cpu%=/ { n++; if (n % 3 == 1) { print "  [resources " $0 "]"; fflush() } next }
' &
VIEW=$!

trap 'echo; echo "Stopping training..."; kill $TP 2>/dev/null' INT TERM
wait $TP; CODE=$?
# wait returns early when Ctrl+C interrupts it: make sure the job has really exited
while kill -0 $TP 2>/dev/null; do sleep 1; done
sleep 1; pkill -P $$ tail 2>/dev/null; kill $VIEW 2>/dev/null; wait $VIEW 2>/dev/null
trap - INT TERM

echo
[ $CODE -ne 0 ] && echo "Training ended with code $CODE (stopped, or an error: see $LOG)."
.venv/bin/python scripts/train/summarize_run.py
