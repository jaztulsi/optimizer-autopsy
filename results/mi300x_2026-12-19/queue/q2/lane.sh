#!/bin/bash
# Second lane: runs beside prereg-v3, starting only once seed 1 is timed (cost_rule.txt).
B=/shared-docker/oa
. $B/env.sh
CK=$EXEA_CHECKPOINT_DIR PY=$CK/venv/bin/python DATA=$CK/data/proxy X=$CK/extra
CFG=results/mi300x_2026-10-27/t1_pilot/config.yaml PCFG=research/experiments/proxy/config.yaml
P=4 VMAX=60  # jobs in this lane; no new job starts above VMAX% VRAM, which leaves prereg its headroom
mkdir -p $X
for t in v3 main pr58 pr61 kick; do mkdir -p $B/$t/data; [ -e $B/$t/data/proxy ] || ln -s $DATA $B/$t/data/proxy; done

echo "waiting for cost_rule.txt $(date -u +%T)"
while [ ! -e $CK/prereg_v3/cost_rule.txt ]; do sleep 20; done
echo "lane start $(date -u +%FT%TZ)"; cat $CK/prereg_v3/cost_rule.txt

vram() { local d; for d in /sys/class/drm/card*/device; do [ -e $d/mem_info_vram_used ] && { echo $((100 * $(cat $d/mem_info_vram_used) / $(cat $d/mem_info_vram_total))); return; }; done; echo 0; }
run() {  # run NAME TREE cmd...
  local n=$1 t=$2; shift 2
  [ -e "$X/$n.done" ] && return
  while [ "$(jobs -rp | wc -l)" -ge $P ] || [ "$(vram)" -ge $VMAX ]; do sleep 20; done
  mkdir -p "$X/$n"
  { echo "$n start $(date -u +%T) vram=$(vram)% $(git -C $B/$t rev-parse --short HEAD): $*"
    if (cd $B/$t && "$@") >> "$X/$n.log" 2>&1; then touch "$X/$n.done"; echo "$n done $(date -u +%T)"
    else echo "$n FAILED rc=$? $(date -u +%T)"; fi; } &
  sleep 45  # let its VRAM show before the next admission
}
M="$PY -m research.autopsy.mve --config $CFG --data-dir $DATA"
R="--horizons 1,20,100,200,999 --battery repair --lag 3"

# Research's ranked list (PR #61), then Avyank's, C3, RML, clean-kick
run h2h_inj1000 pr61 $PY -m research.autopsy.head_to_head --cfg $PCFG --data $DATA --inject 1000 --steps 300 --c 10 100 --out $X/h2h_inj1000/h2h_s1337.json
for s in 1 2 3 4; do run iso_s$s pr61 env PYTHONPATH=. $PY $B/iso_calib.py --cfg $PCFG --data $DATA --seed $s --out $X/iso_s$s/iso_s$s.json; done
run muon_inj1000 pr61 $PY -m research.repair.muon_bench --cfg $PCFG --data $DATA --inject 1000 --steps 300 --c 30 300 3000 --ns-steps 5 3 --out $X/muon_inj1000/muon_s1337.json
run curvature v3 env EVIDENCE_OUT=$X/curvature timeout -k 30 40m $PY -m cProfile -o $X/curvature/profile.pstats -m research.gpu.curvature_run
run g0_inert v3 sh -c "G=$X/g0_inert Q='$PY -m research.gpu.xproc_gate'; \$Q prime --out \$G && \$Q fork --out \$G --tag a && \$Q fork --out \$G --tag p --probation-inert && \$Q compare --out \$G"
for s in 1 2 3; do for i in 1000 1800; do run c3cwb_s${s}_inj$i pr58 $M --kind corrupt_batch --seed $s --inject-step $i $R --cwb --c3 --out $X/c3cwb_s${s}_inj$i; done; done
sed 's/ P=5$/ P=2/' $B/main/research/gpu/exea_rml.sh > $B/main/research/gpu/exea_rml_p2.sh
run rml main bash research/gpu/exea_rml_p2.sh
run localizer main sh -c "$PY -m research.spikes.capture --selfcheck --out $X/localizer/selfcheck && $PY -m research.spikes.capture --battery --out $X/localizer/spikes && $PY -m research.gpu.localize_run --battery $X/localizer/spikes --out $X/localizer/localize"
run clean_kick kick $PY -m research.autopsy.clean_kick --config $PCFG --data-dir $DATA --out $X/clean_kick

# the rest of what exists
run h2h_inj1800 pr61 $PY -m research.autopsy.head_to_head --cfg $PCFG --data $DATA --inject 1800 --steps 300 --c 10 100 --out $X/h2h_inj1800/h2h.json
run muon_inj1800 pr61 $PY -m research.repair.muon_bench --cfg $PCFG --data $DATA --inject 1800 --steps 300 --c 30 300 3000 --ns-steps 5 3 --out $X/muon_inj1800/muon.json
for s in 1 2 3; do for k in repeat_ngram hard_rows lr_bump; do for i in 1000 1800; do run kind_${k}_s${s}_inj$i main $M --kind $k --seed $s --inject-step $i $R --cwb --out $X/kind_${k}_s${s}_inj$i; done; done; done
for k in v_bitflip m_bitflip; do for bit in 27 30; do run fault_${k}_b$bit main $M --kind $k --fault-bit $bit --seed 1 --inject-step 1000 $R --cwb --out $X/fault_${k}_b$bit; done; done
run fault_sdc main $M --kind sdc_grad --fault-bit 30 --seed 1 --inject-step 1000 $R --cwb --out $X/fault_sdc
for i in 1000 1800; do run order_inj$i main $M --kind corrupt_batch --seed 1 --inject-step $i --horizons 1,20,100,200,999 --taus 0 --c2-taus 0 --dts= --data-forks 8 --out $X/order_inj$i; done
run spike_run main env EVIDENCE_OUT=$X/spike_run $PY -m research.gpu.spike_run
run baseline_checks main $PY -m research.gpu.baseline_gpu_checks --out $X/baseline_checks
run step_timer main $PY -m research.gpu.step_timer
wait
echo "lane jobs finished $(date -u +%T); waiting for prereg to end for triage"
while [ ! -e $B/q/10_prereg_v3.sh.ran ]; do sleep 60; done
(cd $B/main && $PY -m research.repair.triage $CK/prereg_v3/*/*.json) > $X/triage.log 2>&1; echo "triage rc=$?"
echo "LANE DONE $(date -u +%FT%TZ)"
