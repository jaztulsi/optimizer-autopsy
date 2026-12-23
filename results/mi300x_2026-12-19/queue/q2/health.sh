# prints one line per problem; the caller compares it with the last look
cd /shared-docker/oa
grep -HE "FAILED|rc=[1-9]" q2/lane.log q2/loc.log q2/loc_report.log ckpt/prereg_v3/queue.log ckpt/rml/queue.log queue.log 2>/dev/null
grep -rlE "Traceback|OutOfMemory" --include=*.log ckpt/prereg_v3 ckpt/extra ckpt/rml q2 2>/dev/null
grep -q "LANE DONE" q2/lane.log || pgrep -f q2/lane.sh >/dev/null || echo "lane 2 script died"
[ -e q/10_prereg_v3.sh.ran ] || pgrep -f exea_prereg_v3.sh >/dev/null || echo "prereg script died"
grep -q "LOC DONE" q2/loc.log || pgrep -f q2/loc.sh >/dev/null || echo "localizer script died"
