#!/bin/bash
# Teacher: Research's three missing ideas, one job at a time beside lane 2. Finished jobs (.done) are skipped on a rerun.
# Spec 2's repair stage follows the spec: only after Spec 1 ran, only at the pilot's passing width, no paired arm if Spec 1 fell.
B=/shared-docker/oa
. $B/env.sh
CK=$EXEA_CHECKPOINT_DIR PY=$CK/venv/bin/python X=$CK/extra P=$CK/prereg_v3
A="--config results/mi300x_2026-10-27/t1_pilot/config.yaml --data-dir $CK/data/proxy"
mkdir -p $B/specs/data $X/ideas_code; [ -e $B/specs/data/proxy ] || ln -s $CK/data/proxy $B/specs/data/proxy
cp $B/specs/research/autopsy/{from_prereg,jetlag,paired_shrink,sustained}.py $X/ideas_code/  # the code is not committed yet
echo "ideas start $(date -u +%FT%TZ) base ee7d5b0 plus:"; (cd $X/ideas_code && md5sum *.py)
bad=0
run() {  # run NAME cmd...
  local n=$1; shift
  [ -e "$X/$n/.done" ] && return 0
  mkdir -p "$X/$n"; exec 9> "$X/$n/.lock"; flock 9; [ -e "$X/$n/.done" ] && return 0; echo "$n start $(date -u +%T): $*"
  if (cd $B/specs && "$@") >> "$X/$n.log" 2>&1; then touch "$X/$n/.done"; echo "$n done $(date -u +%T)"
  else echo "$n FAILED rc=$? $(date -u +%T)"; bad=1; return 1; fi
}
get() { $PY -I -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))" "$1" "$2"; }

run paired_shrink $PY -m research.autopsy.paired_shrink $A --instance $P/s1_inj1000 --instance $P/s1_inj1800 --out $X/paired_shrink
run jetlag $PY -m research.autopsy.jetlag $A --instance $P/s1_inj1000 --out $X/jetlag
run sustained_pilot $PY -m research.autopsy.sustained $A --prereg $P --stage pilot --out $X/sustained_pilot
if [ -e $X/paired_shrink/.done ] && [ -e $X/sustained_pilot/.done ]; then
  W=$(get $X/sustained_pilot/pilot.json passing_width) V=$(get $X/paired_shrink/paired_shrink.json verdict)
  echo "Spec 1 verdict: $V; Spec 2 passing width: $W"
  if [ "$W" = None ]; then echo "Spec 2 gate failed: repair stage not run, as the spec says"
  elif [ "$W" = 20 ] || [ "$W" = 100 ]; then
    np=""; [ "$V" = falsified ] && np=--no-paired
    run sustained_repair $PY -m research.autopsy.sustained $A --prereg $P --stage repair --width $W --seeds 2,3,4 $np --out $X/sustained_repair
  else echo "sustained_repair FAILED rc=bad-width $(date -u +%T)"; bad=1; fi
fi

# Spec 1 passed on seed 1 (06:00 UTC), and the spec asks for a repeat on more seeds before any claim. Decided 2026-12-20 06:02 UTC,
# before any of these ran: all six other prereg-v3 seeds, same code, same rule, every seed reported whatever it shows.
if [ -e $X/paired_shrink/.done ]; then for s in 2 3 4 5 6 7; do
  run paired_shrink_s$s $PY -m research.autopsy.paired_shrink $A --instance $P/s${s}_inj1000 --instance $P/s${s}_inj1800 --out $X/paired_shrink_s$s
done; fi
[ $bad = 0 ] && echo "IDEAS DONE $(date -u +%FT%TZ)" || echo "IDEAS STOPPED $(date -u +%FT%TZ)"
