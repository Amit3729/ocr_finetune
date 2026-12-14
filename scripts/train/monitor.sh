#!/bin/bash
# Log CPU, memory (process + its workers) and swap every 10 s until process PID exits.
# Usage: bash scripts/train/monitor.sh PID LOGFILE
PID=$1; LOG=$2
while kill -0 "$PID" 2>/dev/null; do
  KIDS=$(pgrep -P "$PID" | tr '\n' ' ')
  GRAND=""; for k in $KIDS; do GRAND="$GRAND $(pgrep -P "$k" | tr '\n' ' ')"; done
  ps -o pcpu=,rss= -p "$(echo $PID $KIDS $GRAND | tr ' ' ',')" 2>/dev/null \
    | awk -v t="$(date +%T)" -v sw="$(sysctl -n vm.swapusage | awk '{print $6}')" \
      '{c+=$1; m+=$2} END{printf "%s cpu%%=%.0f rssGB=%.2f swapUsed=%s\n", t, c, m/1048576, sw}' >> "$LOG"
  sleep 10
done
