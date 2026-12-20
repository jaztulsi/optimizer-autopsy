. ../lib.sh; tree v3
G=$CK/prereg_v3/g0_inert Q="$PY -m research.gpu.xproc_gate"; mkdir -p $G
{ $Q prime --out $G && $Q fork --out $G --tag a && $Q fork --out $G --tag p --probation-inert && $Q compare --out $G; } > $G/log.txt 2>&1; tail -3 $G/log.txt
C=$CK/prereg_v3/curvature; mkdir -p $C
EVIDENCE_OUT=$C timeout -k 30 14m $PY -m cProfile -o $C/profile.pstats -m research.gpu.curvature_run > $C/log.txt 2>&1; echo curvature rc=$?
