[ "$(cat 00_setup.sh.ran)" = 0 ] || exit 1
cd /shared-docker/oa/v3
bash research/gpu/exea_prereg_v3.sh
# second pass retries any job that failed once (finished jobs are skipped)
[ -e $EXEA_CHECKPOINT_DIR/prereg_v3/ALL_DONE ] || EXEA_SESSION_COUNT=2 bash research/gpu/exea_prereg_v3.sh
