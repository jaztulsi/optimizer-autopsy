. ../lib.sh; tree main
M="$PY -m research.autopsy.mve --config $CFG --data-dir $DATA"
R="--horizons 1,20,100,200,999 --battery repair --lag 3 --cwb"
for s in 1 2 3; do
  for k in repeat_ngram hard_rows lr_bump; do for i in 1000 1800; do run kind_${k}_s${s}_inj$i $M --kind $k --seed $s --inject-step $i $R --out $X/kind_${k}_s${s}_inj$i; done; done
done
for k in v_bitflip m_bitflip; do for bit in 27 30; do run fault_${k}_b$bit $M --kind $k --fault-bit $bit --seed 1 --inject-step 1000 $R --out $X/fault_${k}_b$bit; done; done
run fault_sdc $M --kind sdc_grad --fault-bit 30 --seed 1 --inject-step 1000 $R --out $X/fault_sdc
for i in 1000 1800; do run order_inj$i $M --kind corrupt_batch --seed 1 --inject-step $i --horizons 1,20,100,200,999 --taus 0 --c2-taus 0 --dts= --data-forks 8 --out $X/order_inj$i; done
run spike_run env EVIDENCE_OUT=$X/spike_run $PY -m research.gpu.spike_run
run baseline_checks $PY -m research.gpu.baseline_gpu_checks --out $X/baseline_checks
run step_timer $PY -m research.gpu.step_timer
wait
$PY -m research.repair.triage $CK/prereg_v3/*/*.json > $X/triage.log 2>&1; echo triage rc=$?
