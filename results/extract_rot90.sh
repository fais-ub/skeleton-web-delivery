#!/bin/bash
# Extraction of the 20 Ragam clips with --rotate 90.
cd /mnt/c/path/to/skeleton-bench
source .venv/bin/activate
LOG=results/extract_rot90_log.txt
mapfile -t VIDS < <(ls /mnt/c/path/to/dataset/*/*/Ragam*.MP4 | sort -t/ -k10)
N=${#VIDS[@]}
T0=$(date +%s)
echo "START $(date -Iseconds) ragam=$N rotate=90" > $LOG
i=0
for v in "${VIDS[@]}"; do
  i=$((i+1))
  echo "[extract $i/$N] $(basename "$v") ..." >> $LOG
  python src/extract_pose.py "$v" --rotate 90 --overlay >> $LOG 2>&1 || echo "  FAILED rc=$?" >> $LOG
done
echo "END $(date -Iseconds) elapsed_s=$(( $(date +%s)-T0 ))" >> $LOG
