# shared by the later stages
CK=$EXEA_CHECKPOINT_DIR PY=$EXEA_CHECKPOINT_DIR/venv/bin/python DATA=$EXEA_CHECKPOINT_DIR/data/proxy X=$EXEA_CHECKPOINT_DIR/extra
CFG=results/mi300x_2026-10-27/t1_pilot/config.yaml PCFG=research/experiments/proxy/config.yaml P=5
tree() { cd /shared-docker/oa/$1 && mkdir -p data && { [ -e data/proxy ] || ln -s $DATA data/proxy; }; }
run() {  # run NAME cmd...  (skips if done; log and .done under $X)
  local n=$1; shift; [ -e "$X/$n.done" ] && return
  while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do wait -n; done
  { mkdir -p "$X/$n"; echo "$n start $(date -u +%T) $(git rev-parse --short HEAD): $*"
    if "$@" >> "$X/$n.log" 2>&1; then touch "$X/$n.done"; echo "$n done $(date -u +%T)"
    else echo "$n FAILED rc=$? $(date -u +%T)"; fi; } &
}
