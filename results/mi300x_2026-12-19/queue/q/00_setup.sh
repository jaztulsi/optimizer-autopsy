set -ex
B=/shared-docker/oa CK=$EXEA_CHECKPOINT_DIR
git config --global --add safe.directory "*"
cd $B/v3
pip install -q -r research/requirements.txt
ln -sfn /opt/venv $CK/venv
$CK/venv/bin/python -c "import torch; print(torch.__version__); assert torch.version.hip and torch.cuda.is_available()"
[ -e $CK/data/proxy/train.bin ] || $CK/venv/bin/python -m research.data.prepare proxy --out-root $CK/data
ls -l $CK/data/proxy; cat $CK/data/proxy/meta.json
pip freeze > $CK/prereg_v3/env/pip_freeze_s1.txt
rocm-smi --showproductname --showdriverversion > $CK/prereg_v3/env/gpu_info_s1.txt
