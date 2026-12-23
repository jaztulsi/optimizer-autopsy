#!/bin/bash
# Check of sup.sh on a fake box with fake docker/pgrep/rocm-smi: bash sup_test.sh sup.sh guard.py. No real job is touched.
S=$1; export G=$2; T=$(mktemp -d); mkdir -p "$T/bin"; export PATH=$T/bin:$PATH CALLS=$T/calls ALIVE=$T/alive GPU_USE=99
cat > "$T/bin/docker" <<'F'
#!/bin/bash
[ "$1" = inspect ] && { [ -e "$CALLS.down" ] && echo false || echo true; exit; }
echo "$*" >> "$CALLS"
F
cat > "$T/bin/pgrep" <<'F'
#!/bin/bash
grep -qE -- "$2" "$ALIVE"
F
printf '#!/bin/bash\necho "GPU[0] : GPU use (%%): 99"\n' > "$T/bin/rocm-smi"; chmod +x "$T"/bin/*
X=$T/b/ckpt/extra; V=$T/b/ckpt/prereg_v3; Q=$T/b/q2; SF=$Q/STATUS.txt
new() { rm -rf "$T/b" "$CALLS" "$CALLS.down"; mkdir -p "$T/b"/{q,q2,ckpt/prereg_v3,ckpt/extra}; : > "$CALLS"; echo "oa/q2/ideas.sh" > "$ALIVE"; touch $V/ALL_DONE $Q/PARKED; echo "x start" > $V/queue.log; }
imp() { mkdir -p $X/sustained_repair $X/paired_shrink_s{2,3,4,5,6,7}; touch $X/sustained_repair/.done $X/paired_shrink_s{2,3,4,5,6,7}/.done; }
go() { B=$T/b ONCE=1 bash "$S" > "$T/out" 2>&1; }
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; cat "$CALLS" "$SF" "$T/out"; fi; }
n() { grep -c "$1" "$CALLS"; }
new; go; ok "healthy and parked: touches nothing, nothing needed" '[ ! -s "$CALLS" ] && grep -qx "need *" $SF && ! grep -q EVERY $SF && grep -q "finished: parked" $SF'
new; : > "$ALIVE"; go; ok "important tests died: restarted once" '[ "$(n ideas.sh)" = 1 ] && [ "$(wc -l < $CALLS)" = 1 ]'
go; go; ok "died three times: two restarts, then flagged" '[ "$(n ideas.sh)" = 2 ] && grep -q "failed twice" $SF'
new; echo "oa/q2/seeds_rev.sh" > "$ALIVE"; go; ok "only the reverse list alive: no restart" '[ ! -s "$CALLS" ]'
new; : > "$ALIVE"; imp; go; ok "important done, rest parked: finished, parked stays off" '[ ! -s "$CALLS" ] && grep -q "EVERYTHING FINISHED" $SF'
new; imp; rm $X/paired_shrink_s7/.done; go; ok "one seed missing: not finished" '! grep -q EVERY $SF'
new; imp; rm $Q/PARKED; : > "$ALIVE"; go; ok "unparked: later list started" '[ "$(n later.sh)" = 1 ]'
new; imp; rm $Q/PARKED; echo "LATER DONE x" > $Q/later.log; : > "$ALIVE"; go; ok "later list done: finished" '[ ! -s "$CALLS" ] && grep -q EVERY $SF'
new; echo "b FAILED rc=1 01:02:03" > $Q/seeds_rev.log; go; ok "crash reaches STATUS" 'grep -q "^crashes.*b FAILED" $SF && grep -q "^need.*CRASHED b" $SF'
new; echo "b REFUSED 01:02:03: the same test already finished as a" > $Q/later.log; go; ok "refused test is shown, not called a crash" 'grep -q "^refused.*b REFUSED" $SF && grep -qx "need *" $SF'
new; G=/nonexistent go; ok "broken guard is reported" 'grep -q "^need.*guard.py broke" $SF'
new; touch "$CALLS.down"; go; ok "container down: started" 'grep -q "start oa" "$CALLS"'
new; rm $V/ALL_DONE; : > "$ALIVE"; echo "oa/q2/ideas.sh" > $ALIVE; echo "G0 FAILED (x)" >> $V/queue.log; go; ok "prereg G0 failure: never restarted" '[ ! -s "$CALLS" ] && grep -q "G0 failed" $SF'
rm -rf "$T"
