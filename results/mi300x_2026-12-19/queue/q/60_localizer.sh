. ../lib.sh; tree main; P=1
run capture_selfcheck $PY -m research.spikes.capture --selfcheck --out $X/capture_selfcheck; wait
$PY -m research.spikes.capture --battery --out $X/spikes > $X/capture_battery.log 2>&1; echo capture rc=$?
EVIDENCE_OUT=$X $PY -m research.gpu.localize_run --battery $X/spikes --out $X/localize > $X/localize.log 2>&1; echo localize rc=$?
