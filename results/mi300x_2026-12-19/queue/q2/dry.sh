B=/shared-docker/oa; . $B/env.sh; PY=$EXEA_CHECKPOINT_DIR/venv/bin/python
export HIP_VISIBLE_DEVICES=-1
chk(){ t=$1 m=$2; shift 2; h=$(cd $B/$t && timeout 50 $PY -m $m --help 2>&1) || { echo "BAD $t $m: $(echo "$h"|tail -2)"; return; }; for f in "$@"; do grep -qe "$f" <<<"$h" || echo "MISSING $t $m $f"; done; echo "ok $t $m"; }
chk main research.autopsy.mve --fault-bit v_bitflip m_bitflip sdc_grad repeat_ngram hard_rows lr_bump --data-forks --c2-taus --dts --taus --cwb --lag repair appeal echo &
chk kick research.autopsy.clean_kick --config --data-dir --out &
chk pr61 research.autopsy.head_to_head --inject --steps --c &
chk main research.gpu.baseline_gpu_checks --out &
wait
cd $B/main; ls research/gpu/spike_run.py research/gpu/step_timer.py research/repair/triage.py
grep -n "argparse\|sys.argv\|EVIDENCE_OUT\|kaggle\|__main__" research/gpu/spike_run.py research/gpu/step_timer.py research/repair/triage.py
