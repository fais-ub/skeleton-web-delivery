#!/bin/bash
# Main benchmark run on the Linux filesystem; results are copied back to the Windows side.
set -e
export PATH="$HOME/.local/node/bin:$PATH"
C=/mnt/c/path/to/skeleton-bench
cd ~/skeleton-bench
cp "$C/src/extract_pose.py" src/
rm -f data/skeleton_main/Ragam*.npz
cp "$C"/data/skeleton_main/*.npz data/skeleton_main/
cp "$C"/data/skeleton/Ragam*.npz data/skeleton/
cp "$C/results/dataset_characteristics.csv" results/
source .venv/bin/activate
LOG=results/main/run_log.txt
mkdir -p results/main
T0=$(date +%s)
echo "START main (rotate=90 Ragam) $(date -Iseconds)" > $LOG
python src/run_python_bench.py --input data/skeleton_main --tag main --runs 30 --warmup 3 >> $LOG 2>&1
echo "PYTHON_DONE main $(date -Iseconds) elapsed_s=$(( $(date +%s)-T0 ))" >> $LOG
(cd web && node run_browser_bench.mjs --tag main --runs 30 --warmup 3) >> $LOG 2>&1
echo "BROWSER_DONE main $(date -Iseconds) elapsed_s=$(( $(date +%s)-T0 ))" >> $LOG
python src/analyze.py --tag main >> $LOG 2>&1
echo "ANALYZE_DONE main $(date -Iseconds) elapsed_s=$(( $(date +%s)-T0 ))" >> $LOG
cp -a results/main/. "$C/results/main/"
echo COPIED >> "$C/results/main/run_log.txt"
