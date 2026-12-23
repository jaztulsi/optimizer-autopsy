#!/bin/bash
# Teacher: the same six-seed repeat as seeds.sh, from the other end, so two seeds run at once. Locks stop doubles.
. /shared-docker/oa/q2/runlib.sh
for s in 7 6 5 4 3 2; do
  one paired_shrink_s$s specs $PY -m research.autopsy.paired_shrink --config results/mi300x_2026-10-27/t1_pilot/config.yaml --data-dir $DATA --instance $CK/prereg_v3/s${s}_inj1000 --instance $CK/prereg_v3/s${s}_inj1800 --out $X/paired_shrink_s$s
done
echo "reverse seeds runner ended $(date -u +%FT%TZ)"
