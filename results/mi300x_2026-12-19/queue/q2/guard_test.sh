#!/bin/bash
# Check of guard.py watch on a fake box: bash guard_test.sh path/to/guard.py. Touches no real test.
G=$1; T=$(mktemp -d); export B=$T GPU_USE=90; mkdir -p $T/q2 $T/ckpt/extra $T/ckpt/prereg_v3
echo 'import time,sys
t=time.time()
while time.time()-t<300:
    if "busy" in sys.argv[0]: sum(range(10**5))
    else: time.sleep(1)' | tee $T/busy.py > $T/idle.py
hm() { date -u -d "$1 min ago" +%T; }
w() { python3 $G watch; }
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$o"; fi; }
clean() { kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; rm -rf $T/q2/* $T/ckpt/extra/*; GPU_USE=90; }
job() { mkdir -p $T/ckpt/extra/$1; python3 $T/${2:-busy}.py --seed ${3:-1} --out $T/ckpt/extra/$1 & }   # fake test process
st() { echo "$1 start $(hm $2): python3 $T/busy.py --seed ${3:-1} --out $T/ckpt/extra/$1" >> $T/q2/a.log; }
dn() { echo "$1 ${3:-done} $(hm $2)" >> $T/q2/a.log; }

st a 5; job a; touch $T/ckpt/extra/a/x.json; o=$(w); ok "healthy test: silent" '[ -z "$o" ]'
clean; st a 5; dn a 2 "FAILED rc=1"; o=$(w); ok "crash seen at once" '[ "$o" = "CRASHED a" ]'
st a 1; job a; touch $T/ckpt/extra/a/x; o=$(w); ok "retry running: crash line goes away" '[ -z "$o" ]'
clean; st a 5; o=$(w); ok "killed without an end line" 'echo "$o" | grep -q "^DIED a"'
echo "a STOPPED $(hm 0)" >> $T/q2/a.log; o=$(w); ok "stopped on purpose: silent" '[ -z "$o" ]'
clean; st a 60 1; dn a 50; touch $T/ckpt/extra/a.done; st b 25 2; job b busy 2; touch $T/ckpt/extra/b/x; o=$(w); ok "25 min against 10 for a like test" 'echo "$o" | grep -q "^TOO SLOW b: over 20 min"'
clean; st a 60 1; dn a 50; touch $T/ckpt/extra/a.done; st b 15 2; job b busy 2; touch $T/ckpt/extra/b/x; o=$(w); ok "15 min against 10: still fine" '[ -z "$o" ]'
clean; st a 80; job a; touch -d "80 min ago" $T/ckpt/extra/a/x; o=$(w); ok "nothing saved for 80 min" 'echo "$o" | grep -q "^SAVES NOTHING a"'
clean; st a 95; job a; touch $T/ckpt/extra/a/x; o=$(w); ok "95 min, nothing like it" 'echo "$o" | grep -q "^TOO SLOW a: over 90 min"'
clean; st a 5; job a; echo "Traceback (most recent call last):" > $T/ckpt/extra/a.log; o=$(w); ok "error text in a running log" '[ "$o" = "ERROR TEXT in a.log" ]'
clean; st a 9; job a idle; touch $T/ckpt/extra/a/x; w >/dev/null; sed -i -E "s/\[([0-9.]+), /[$(($(date +%s)-400)), /" $T/q2/guard_state.json; o=$(w); ok "frozen process" 'echo "$o" | grep -q "^FROZEN"'
clean; st a 9; job a busy; touch $T/ckpt/extra/a/x; w >/dev/null; sed -i -E "s/\[([0-9.]+), [0-9.]+/[$(($(date +%s)-400)), -9/" $T/q2/guard_state.json; o=$(w); ok "working process is not called frozen" '[ -z "$o" ]'
clean; st a 5; st b 5; job a; job b; touch $T/ckpt/extra/{a,b}/x; o=$(w); ok "same test twice" 'echo "$o" | grep -q "^TWICE"'
clean; st a 120; job a; sleep .5; kill -STOP $!; o=$(w); ok "paused test: silent" '[ -z "$o" ]'; kill -CONT $!
clean; st a 5; job a; touch $T/ckpt/extra/a/x; GPU_USE=3; w >/dev/null; w >/dev/null; o=$(w); ok "GPU idle in three looks" 'echo "$o" | grep -q "^GPU IDLE"'
clean; o=$(w); GPU_USE=0; w; o=$(w); ok "nothing to do: silent" '[ -z "$o" ]'
clean; st a 4; mkdir -p $T/ckpt/extra/a; (flock 9; exec sleep 60) 9> $T/ckpt/extra/a/.lock & sleep .3; touch $T/ckpt/extra/a/x; o=$(w); ok "shell holds the lock: alive" '[ -z "$o" ]'
clean; rm -rf $T
