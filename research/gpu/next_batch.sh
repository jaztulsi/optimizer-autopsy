#!/bin/bash
# The next small MI300X batch, in the order Jasraj set on 2026-12-20. It starts nothing without GO=1, and GO=1 needs
# Jasraj's go-ahead for that GPU session. Without GO it only prints the plan.
#
#   EXEA_CHECKPOINT_DIR=/path/on/the/box GO=1 bash research/gpu/next_batch.sh      # add MUON=1 for part 3
#
#   1. Spec 1, the paired shrink: what is left of seeds 4-7. Seed 7 step 1000 finished on 2026-12-20.    25,547 steps
#   2. RML undo vs ZClip vs doing nothing: seeds 1-7, steps 1000 and 1800, doses 10 and 100.             46,200 steps
#   3. Muon stall check without the slow exact-SVD arms; only with MUON=1, and only once 1 and 2 are done. 5,500 steps
#
# GPU-hours [estimate]: 1 is 0.17 and 2 is 0.31, at prereg-v3's measured 23.8 ms per step (seed 1: 65,584 steps in
# 1,560 s of wall time, four runs at once, held-out evals included). At half that speed they are 0.34 and 0.61. HOURS
# caps 1 + 2 together (default 1.2). Part 3's step time has never been measured, so it has its own cap of 0.5 h.
#
# Needs a tree with PR #61 and PR #62 in it, the venv and the proxy data (queue/q/00_setup.sh in PR #62's results).
# Saved: Spec 1 after each seed and step, parts 2 and 3 after every run. Run the same command again to carry on.
# Copy $OUT off the box before it closes.
set -u
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # before any python imports torch (CLAUDE.md section 1)
CK=${EXEA_CHECKPOINT_DIR:?set it to the box folder that holds venv/ and data/proxy}
PY=$CK/venv/bin/python DATA=$CK/data/proxy OUT=$CK/next_batch P=4
R=results/mi300x_2026-12-19 PROXY=research/experiments/proxy/config.yaml

spec1() {
  local s
  for s in s4_inj1000 s4_inj1800 s5_inj1000 s5_inj1800 s6_inj1000 s6_inj1800 s7_inj1800; do
    echo "spec1_$s research.autopsy.paired_shrink --config results/mi300x_2026-10-27/t1_pilot/config.yaml" \
      "--data-dir $DATA --instance $R/prereg_v3/$s --out $OUT/spec1_$s"
  done
}
h2h() {
  local s
  for s in 1 2 3 4 5 6 7; do
    echo "h2h_s$s research.autopsy.h2h_seeds --cfg $PROXY --data $DATA --seed $s --out $OUT/h2h_s$s/h2h.json"
  done
}
muon() {
  echo "muon_inj1000 research.repair.muon_bench --cfg $PROXY --data $DATA --inject 1000 --steps 300 --c 30 300 3000" \
    "--ns-steps 5 --arms B* B*_again B*_deflate B0 ZClip RML_undo_m deflate --out $OUT/muon_inj1000/muon.json"
}

one() {  # one NAME MODULE ARGS...
  local n=$1 left=$((END - $(date +%s))) rc; shift
  [ -e "$OUT/$n/.done" ] && return 0
  [ "$left" -gt 0 ] || { echo "$n not started: the time cap is reached"; return 0; }
  # Spec 1 reads its reference arms from prereg-v3, so it stops if this box does not replay them bit for bit.
  if [[ $n = spec1_* ]] && grep -qs "does not replay" "$OUT"/spec1_*.log; then
    echo "$n skipped: this box does not replay prereg-v3"; return 0
  fi
  mkdir -p "$OUT/$n"
  echo "$n start $(date -u +%T)"
  timeout -k 30 "$left" "$PY" -m "$@" >> "$OUT/$n.log" 2>&1; rc=$?
  if [ $rc = 0 ]; then touch "$OUT/$n/.done"; echo "$n done $(date -u +%T)"
  else echo "$n FAILED rc=$rc $(date -u +%T): see $n.log"; fi
}
pool() { xargs -P "$P" -L 1 bash -c 'one "$@"' _; }
missing() { while read -r n _; do [ -e "$OUT/$n/.done" ] || echo "$n"; done; }

if [ "${GO:-}" != 1 ]; then
  echo "PLAN ONLY, nothing started (GO=1 starts it, after Jasraj's go-ahead):"
  { spec1; h2h; [ "${MUON:-}" = 1 ] && muon; } | cat -n
  exit 0
fi

for f in "$PY" "$DATA/train.bin" "$DATA/val.bin" research/autopsy/h2h_seeds.py; do
  [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
for s in 4 5 6 7; do
  ls $R/prereg_v3/s${s}_inj1000/*_core.json $R/prereg_v3/s${s}_inj1800/*_core.json > /dev/null || exit 1
done
for f in from_prereg paired_shrink; do  # the exact code that ran seeds 1-3
  [ -e research/autopsy/$f.py ] || cp $R/extra/ideas_code/$f.py research/autopsy/ || exit 1
  cmp research/autopsy/$f.py $R/extra/ideas_code/$f.py || { echo "$f.py is not the version seeds 1-3 ran"; exit 1; }
done
mkdir -p "$OUT"
exec > >(tee -a "$OUT/queue.log") 2>&1
echo "=== start $(date -u +%FT%TZ) code $(git rev-parse --short HEAD 2>/dev/null || cat COMMIT)"

export -f one
export OUT PY END=$(($(date +%s) + $(awk -v h="${HOURS:-1.2}" 'BEGIN { printf "%d", h * 3600 }')))
{ spec1; h2h; } | pool
left=$({ spec1; h2h; } | missing)
if [ -n "$left" ]; then
  echo "NOT DONE: $(echo $left)"
else
  "$PY" -m research.autopsy.h2h_seeds --score "$OUT"/h2h_s[1-7]/h2h.json
  if [ "${MUON:-}" = 1 ]; then
    END=$(($(date +%s) + 1800))
    muon | pool
  fi
fi
echo "=== end $(date -u +%FT%TZ): copy $OUT off the box now"
