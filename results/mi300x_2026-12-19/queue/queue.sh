#!/bin/bash
# runs q/NN_*.sh in name order, one at a time; new files can be added while it runs
cd /shared-docker/oa/q
while true; do
  s=$(for f in *.sh; do [ -e "$f" ] && [ ! -e "$f.ran" ] && echo "$f"; done | sort | head -1)
  [ -z "$s" ] && { sleep 20; continue; }
  echo "$s start $(date -u +%FT%TZ)"; (. ../env.sh; bash "$s") > "$s.log" 2>&1; rc=$?
  echo "$rc" > "$s.ran"; echo "$s rc=$rc $(date -u +%FT%TZ)"
done
