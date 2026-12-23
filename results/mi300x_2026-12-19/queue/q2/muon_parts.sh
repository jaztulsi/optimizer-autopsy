#!/bin/bash
# Teacher: muon_inj1800 in two halves (one per --ns-steps). Retries a half once. Both done -> muon_inj1800.done
Q=/shared-docker/oa/q2 X=/shared-docker/oa/ckpt/extra; . /shared-docker/oa/env.sh; cd /shared-docker/oa/pr61
half() { for try in 1 2; do echo "muon_inj1800_ns$1 start $(date -u +%T)"
  if $EXEA_CHECKPOINT_DIR/venv/bin/python $Q/muon_parts.py 1800 $1 $X/muon_inj1800/muon_ns$1.json >> $X/muon_inj1800_ns$1.log 2>&1; then echo "muon_inj1800_ns$1 done $(date -u +%T)"; return 0; fi
  echo "muon_inj1800_ns$1 FAILED rc=$? try $try $(date -u +%T)"; done; return 1; }
half 5 & a=$!; half 3 & b=$!; wait $a; ra=$?; wait $b; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] && touch $X/muon_inj1800.done && echo "MUON PARTS DONE $(date -u +%T)"
