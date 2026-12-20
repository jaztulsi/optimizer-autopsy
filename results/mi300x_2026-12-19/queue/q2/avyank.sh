#!/bin/bash
# Avyank first (run beside both lanes). The .done markers make lane.sh skip these two.
B=/shared-docker/oa; . $B/env.sh
CK=$EXEA_CHECKPOINT_DIR PY=$CK/venv/bin/python X=$CK/extra
for t in v3 main; do mkdir -p $B/$t/data; [ -e $B/$t/data/proxy ] || ln -s $CK/data/proxy $B/$t/data/proxy; done
mkdir -p $X/curvature $X/localizer
(cd $B/v3 && EVIDENCE_OUT=$X/curvature timeout -k 30 40m $PY -m cProfile -o $X/curvature/profile.pstats -m research.gpu.curvature_run) > $X/curvature.log 2>&1; echo "curvature rc=$? $(date -u +%T)" &
(cd $B/main && $PY -m research.spikes.capture --selfcheck --out $X/localizer/selfcheck && $PY -m research.spikes.capture --battery --out $X/localizer/spikes && $PY -m research.gpu.localize_run --battery $X/localizer/spikes --out $X/localizer/localize) > $X/localizer.log 2>&1; echo "localizer rc=$? $(date -u +%T)" &
wait; echo "AVYANK DONE $(date -u +%T)"
