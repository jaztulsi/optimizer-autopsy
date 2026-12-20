#!/bin/bash
# One localize_run process per capture run (the --battery loop re-seeds after CUDA init and crashes).
B=/shared-docker/oa; . $B/env.sh
export PY=$EXEA_CHECKPOINT_DIR/venv/bin/python L=$EXEA_CHECKPOINT_DIR/extra/localizer
mkdir -p $L/per_run; cd $B/main
find $L/spikes -name run.json -printf "%h\n" | sort | xargs -P 2 -I{} sh -c 'n=$(basename {}); $PY -m research.gpu.localize_run --run {} --out $L/per_run/$n > $L/per_run/$n.log 2>&1; echo "$n rc=$?"'
echo "LOC DONE $(date -u +%T)"
