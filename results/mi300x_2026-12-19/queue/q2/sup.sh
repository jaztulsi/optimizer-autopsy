#!/bin/bash
# Box-side helper: every minute, run the guard (guard.py), restart what died, retry what failed (2 tries at most),
# and write q2/STATUS.txt. Runs on the host, so it needs no laptop and can restart the container. ONCE=1 = one look.
B=${B:-/shared-docker/oa}; Q=$B/q2; G=${G:-$Q/guard.py}; V=$B/ckpt/prereg_v3; X=$B/ckpt/extra; R10=$B/q/10_prereg_v3.sh.ran
alive() { pgrep -f "$1" > /dev/null; }
say() { echo "$(date -u +%FT%TZ) $*" >> "$Q/sup.log"; }
tries() { cat "$Q/tries_$1" 2>/dev/null || echo 0; }
again() { [ "$(tries "$1")" -lt 2 ] && echo $(($(tries "$1") + 1)) > "$Q/tries_$1"; }  # false once used up

look() {
  local need="" lane=no pre=no ideas=no g0bad=""
  if [ "$(docker inspect -f '{{.State.Running}}' oa 2>/dev/null)" != true ]; then say "container down: starting it"; docker start oa > /dev/null; fi

  # lane 1, prereg-v3: finished jobs are skipped on a rerun, so a restart only does what is missing
  tail -n 3 "$V/queue.log" | grep -q "G0 FAILED" && g0bad=1
  if [ -e "$V/ALL_DONE" ]; then pre=yes
  elif [ -n "$g0bad" ]; then need="$need; prereg G0 failed, nothing restarted"; pre=stuck
  elif ! alive "exea_prereg_v3.sh" && ! alive "autopsy.mve.*prereg_v3/"; then
    if again prereg; then
      say "prereg stopped early: restart, try $(tries prereg)"; [ -e "$R10" ] && mv "$R10" "$R10.try$(tries prereg)"
      alive "oa/queue.sh" || docker exec -d oa bash -c "bash $B/queue.sh >> $B/queue.log 2>&1"
    else need="$need; prereg still has unfinished jobs after 2 restarts"; pre=stuck; fi
  fi

  # the less important tests, parked until go_later.sh
  if [ -e "$Q/PARKED" ]; then lane=parked
  elif ! alive "q2/later.sh"; then
    if tail -n 1 "$Q/later.log" 2>/dev/null | grep -q "LATER DONE"; then lane=yes
    elif again later; then say "parked tests restart, try $(tries later)"
      docker exec -d oa bash -c "bash $Q/later.sh >> $Q/later.log 2>&1"
    else need="$need; the later tests failed twice, see later.log"; lane=stuck; fi
  fi

  # the important tests: ideas.sh does whatever seeds.sh and seeds_rev.sh leave
  if [ -e "$X/sustained_repair/.done" ] && [ "$(ls -d "$X"/paired_shrink_s[2-7]/.done 2>/dev/null | wc -l)" = 6 ]; then ideas=yes
  elif ! alive "q2/(ideas|seeds|seeds_rev).sh"; then
    if again ideas; then say "ideas restart, try $(tries ideas)"
      docker exec -d oa bash -c "bash $Q/ideas.sh >> $Q/ideas.log 2>&1"
    else need="$need; the three ideas failed twice, see ideas.log"; ideas=stuck; fi
  fi

  local flags; flags=$(B=$B timeout 50 python3 "$G" watch 2>&1) || flags="guard.py broke: $(echo "$flags" | tail -n 1)"
  [ -n "$flags" ] && need="$need; $(echo "$flags" | paste -sd";" -)"
  local use; use=$(rocm-smi --showuse 2>/dev/null | sed -n 's/.*GPU use (%): //p')
  { echo "checked   $(date -u +%FT%TZ)   GPU ${use:-?}%"
    echo "prereg    $(ls -d "$V"/*/.done 2>/dev/null | wc -l) of 55 done   finished: $pre"
    echo "later     $(ls "$X"/*.done "$X"/{kind,fault,order,spike,muon}*/.done 2>/dev/null | wc -l) done   finished: $lane"
    echo "important $(ls -d "$X"/{paired_shrink*,jetlag,sustained_*}/.done 2>/dev/null | wc -l) of 10 done   finished: $ideas"
    echo "crashes   $(grep -hE "^[^ ]+ FAILED rc=" "$V/queue.log" "$Q"/{lane,ideas,seeds,seeds_rev,later,muon_parts}.log 2>/dev/null | cut -c1-70 | paste -sd";" -)"
    echo "refused   $(grep -hE " REFUSED | GUARD BROKE " "$Q"/*.log 2>/dev/null | cut -c1-150 | paste -sd";" -)"
    echo "restarts  $(grep -cE 'restart|starting it' "$Q/sup.log" 2>/dev/null)"
    echo "need      ${need#; }"
    [ "$pre" != no ] && [ "$lane" != no ] && [ "$ideas" != no ] && echo "EVERYTHING FINISHED"
  } > "$Q/STATUS.tmp"; mv "$Q/STATUS.tmp" "$Q/STATUS.txt"
  say "$(sed -n 1,3p "$Q/STATUS.txt" | tr -s ' ' | paste -sd'|' -)"
}

touch "$Q/sup.log"
while true; do
  look
  [ -n "${ONCE:-}" ] && exit
  grep -q "EVERYTHING FINISHED" "$Q/STATUS.txt" && { say "all finished, helper stops"; exit; }
  sleep 60
done
