# Source this. one NAME TREE CMD... is the only way a new test starts: lock, repeat check, start/done/FAILED lines.
# FORCE=1 runs a test that guard.py refuses.
B=/shared-docker/oa Q=/shared-docker/oa/q2
. $B/env.sh
CK=$EXEA_CHECKPOINT_DIR PY=$CK/venv/bin/python DATA=$CK/data/proxy X=$CK/extra
one() {
  local n=$1 t=$2 why rc; shift 2
  [ -e "$X/$n.done" ] || [ -e "$X/$n/.done" ] && return 0
  mkdir -p "$X/$n"; exec 9> "$X/$n/.lock"
  flock -w 5 9 || { echo "$n skipped: already running from another list"; return 0; }
  [ -e "$X/$n/.done" ] && return 0
  if [ -z "${FORCE:-}" ]; then
    why=$(cd $B/$t && $PY $Q/guard.py gate "$n" "$@" 2>> "$X/$n.gate.log"); rc=$?
    [ $rc = 3 ] && { echo "$n REFUSED $(date -u +%T): $why"; return 0; }
    [ $rc = 0 ] || echo "$n GUARD BROKE rc=$rc, started anyway, see $n.gate.log"
  fi
  echo "$n start $(date -u +%T): $*"
  if (cd $B/$t && "$@") >> "$X/$n.log" 2>&1; then touch "$X/$n/.done"; echo "$n done $(date -u +%T)"
  else echo "$n FAILED rc=$? $(date -u +%T)"; return 1; fi
}
vram() { local d; for d in /sys/class/drm/card*/device; do [ -e $d/mem_info_vram_used ] && { echo $((100 * $(cat $d/mem_info_vram_used) / $(cat $d/mem_info_vram_total))); return; }; done; echo 0; }
