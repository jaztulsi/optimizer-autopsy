#!/bin/bash
# Teacher: the tests parked on 2026-12-20 for "only important stuff". Start with go_later.sh. Finished ones are skipped.
# Left out on purpose: baseline_checks (ran on 10 Nov) and step_timer (27 Oct).
. /shared-docker/oa/q2/runlib.sh
P=4 VMAX=60; rm -f $Q/later_bad
go() { while [ "$(jobs -rp | wc -l)" -ge $P ] || [ "$(vram)" -ge $VMAX ]; do sleep 20; done; { one "$@" || touch $Q/later_bad; } & sleep 45; }
M="$PY -m research.autopsy.mve --config results/mi300x_2026-10-27/t1_pilot/config.yaml --data-dir $DATA"
R="--horizons 1,20,100,200,999 --battery repair --lag 3 --cwb"
for s in 2 3; do for k in repeat_ngram hard_rows lr_bump; do for i in 1000 1800; do go kind_${k}_s${s}_inj$i main $M --kind $k --seed $s --inject-step $i $R --out $X/kind_${k}_s${s}_inj$i; done; done; done
for k in v_bitflip m_bitflip; do for bit in 27 30; do go fault_${k}_b$bit main $M --kind $k --fault-bit $bit --seed 1 --inject-step 1000 $R --out $X/fault_${k}_b$bit; done; done
go fault_sdc main $M --kind sdc_grad --fault-bit 30 --seed 1 --inject-step 1000 $R --out $X/fault_sdc
# data-order forks only: the first version also reran 7 arms prereg-v3 already has
for i in 1000 1800; do go order_inj$i main $M --battery chaos --data-forks 8 --seed 1 --inject-step $i --horizons 1,20,100,200,999 --out $X/order_inj$i; done
go spike_run main env EVIDENCE_OUT=$X/spike_run $PY -m research.gpu.spike_run
mkdir -p $X/muon_inj1800 $X/muon_inj1000
for n in 5 3; do go muon_inj1800_ns$n pr61 $PY $Q/muon_parts.py 1800 $n $X/muon_inj1800/muon_ns$n.json; done
wait
while pgrep -f 'muon_benc[h].*--inject 1000 ' > /dev/null; do sleep 60; done  # the copy that was paused
[ -e $X/muon_inj1000.done ] || for n in 5 3; do go muon_inj1000_ns$n pr61 $PY $Q/muon_parts.py 1000 $n $X/muon_inj1000/muon_ns$n.json; done
wait
(cd $B/main && $PY -m research.repair.triage $CK/prereg_v3/*/*.json) > $X/triage.log 2>&1 || touch $Q/later_bad
[ -e $Q/later_bad ] && echo "LATER STOPPED $(date -u +%FT%TZ)" || echo "LATER DONE $(date -u +%FT%TZ)"
