#!/usr/bin/env bash
#!/bin/bash
# SBATCH -p docencia 
# SBATCH --gres=gpu:1 
# SBATCH --cpus-per-task=12 
# SBATCH --time=12:00:00 
# SBATCH --job-name=RNA
# SBATCH -o salida_%j.log
# SBATCH --mem=32G
set -euo pipefail

# Script to run train.py in unbuffered mode, wait for completion,
# then rename the log and artifacts using the reported BEST TEST ACCURACY.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$ROOT_DIR"

LOG_TMP="train_tmp.log"
PIDFILE="train.pid"
MODEL="best_model_cifar10.pt"
PLOT="accuracy_plot.png"

echo "Starting training (unbuffered) — logging to $LOG_TMP"
python3 -u train.py > "$LOG_TMP" 2>&1 &
PID=$!
echo $PID > "$PIDFILE"
echo "PID: $PID"

wait $PID
echo "Training finished, parsing best accuracy..."

acc=$(grep -m1 'BEST TEST ACCURACY' "$LOG_TMP" || true)
if [ -n "$acc" ]; then
  # Extract the numeric value after the token 'ACCURACY:'
  acc_val=$(echo "$acc" | awk '{for(i=1;i<=NF;i++) if($i=="ACCURACY:") {print $(i+1); exit}}')
  if [ -n "$acc_val" ]; then
    acc_str=$(printf "%.2f" "$acc_val")
    acc_fname=$(echo "$acc_str" | sed 's/\./_/g')
    newlog="accuracy_${acc_fname}.log"
    mv "$LOG_TMP" "$newlog"
    [ -f "$MODEL" ] && mv "$MODEL" "best_model_${acc_fname}.pt"
    [ -f "$PLOT" ] && mv "$PLOT" "accuracy_plot_${acc_fname}.png"
    echo "Logs and artifacts renamed to include accuracy: $newlog"
    exit 0
  fi
fi

# Fallback if we couldn't parse accuracy
ts=$(date +%Y%m%d_%H%M%S)
newlog="train_${ts}.log"
mv "$LOG_TMP" "$newlog"
echo "Could not find accuracy in log; saved as $newlog"
