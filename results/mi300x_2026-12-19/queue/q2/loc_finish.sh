B=/shared-docker/oa; . $B/env.sh
until grep -q "LOC DONE" $B/q2/loc.log; do sleep 15; done
cd $B/main; HIP_VISIBLE_DEVICES=-1 PYTHONPATH=. $EXEA_CHECKPOINT_DIR/venv/bin/python $B/q2/loc_report.py $EXEA_CHECKPOINT_DIR/extra/localizer; echo "REPORT rc=$?"
