. ../lib.sh; tree pr61; P=3
for i in 1000 1800; do
  run h2h_inj$i $PY -m research.autopsy.head_to_head --cfg $PCFG --data $DATA --inject $i --steps 300 --c 10 100 --out $X/h2h_inj$i/h2h.json
  run muon_inj$i $PY -m research.repair.muon_bench --cfg $PCFG --data $DATA --inject $i --steps 300 --c 30 300 3000 --ns-steps 5 3 --out $X/muon_inj$i/muon.json
done
cat > $X/snap1000.py <<"P"
import sys
from research.configs import load_config
from research.harness.determinism import seed_everything
from research.harness.snapshot import capture, save
from research.harness.trunk import build_model_opt, train_forward
cfg = load_config(sys.argv[1]); seed_everything(cfg.get("seed", 1337), deterministic=True)
model, opt = build_model_opt(cfg, "cuda")
train_forward(model, opt, cfg, sys.argv[2], 0, 1000, "cuda")
save(capture(model, opt, step=1000), sys.argv[3])
P
run refocus sh -c "PYTHONPATH=. $PY $X/snap1000.py $PCFG $DATA $X/refocus/s1000.safetensors && $PY -m research.autopsy.refocus --cfg $PCFG --data $DATA --snapshot $X/refocus/s1000.safetensors --out $X/refocus/refocus.json"
wait
