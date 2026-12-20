. ../lib.sh; tree pr58
for s in 1 2 3; do for i in 1000 1800; do
  run c3cwb_s${s}_inj$i $PY -m research.autopsy.mve --config $CFG --kind corrupt_batch --seed $s --inject-step $i --horizons 1,20,100,200,999 --battery repair --lag 3 --cwb --c3 --data-dir $DATA --out $X/c3cwb_s${s}_inj$i
done; done; wait
