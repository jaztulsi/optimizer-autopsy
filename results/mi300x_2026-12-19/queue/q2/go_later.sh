#!/bin/bash
# One command to run the parked tests: bash /shared-docker/oa/q2/go_later.sh
Q=/shared-docker/oa/q2
pgrep -f 'q2/late[r].sh' > /dev/null && { echo "already running"; exit; }
rm -f $Q/PARKED $Q/tries_later; pkill -CONT -f 'muon_benc[h].*--inject 1000 '
docker exec -d oa bash -c "bash $Q/later.sh >> $Q/later.log 2>&1"
pgrep -f 'q2/su[p].sh' > /dev/null || setsid nohup bash $Q/sup.sh > $Q/sup.out 2>&1 < /dev/null &
echo "parked tests started"
