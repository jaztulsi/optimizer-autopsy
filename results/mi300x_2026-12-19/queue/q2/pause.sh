# Pause two exploratory jobs while the localizer runs; always resume (done, localizer gone, or 60 min).
trap "kill -CONT 7034 8504; echo resumed \$(date -u +%T)" EXIT
kill -STOP 7034 8504; echo "paused muon_inj1000 and c3cwb_s1_inj1000 $(date -u +%T); c3cwb \"seconds\" field includes this pause"
for i in $(seq 360); do grep -q "LOC DONE" /shared-docker/oa/q2/loc.log && break; pgrep -f q2/loc.sh >/dev/null || break; sleep 10; done
