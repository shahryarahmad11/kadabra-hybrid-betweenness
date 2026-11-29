#!/bin/bash
# Sequential baseline on ego-Facebook: Brandes (1 and all threads) + KADABRA (2 lambdas x 5 seeds) + top-k
cd /opt/kadabra/src || exit 1
mkdir -p /opt/kadabra/results
F=/opt/kadabra/data/facebook_combined.txt
OUT=/opt/kadabra/results/facebook_$(hostname).txt
EX=/opt/kadabra/results/facebook_exact.txt
: > $OUT
OMP_NUM_THREADS=1        ./bin/brandes -g $F -o $EX | tee -a $OUT
OMP_NUM_THREADS=$(nproc) ./bin/brandes -g $F -o $EX | tee -a $OUT
for L in 0.01 0.005; do
  for S in 1 2 3 4 5; do
    ./bin/kadabra_seq -g $F -l $L -s $S -o /tmp/ap.txt | tee -a $OUT
    python3 scripts/compare.py $EX /tmp/ap.txt --lambda $L --topk 10 | tee -a $OUT
  done
done
for S in 1 2 3; do
  ./bin/kadabra_seq -g $F -l 0.005 -k 10 -s $S -o /tmp/ap.txt | tee -a $OUT
  python3 scripts/compare.py $EX /tmp/ap.txt --topk 10 | tee -a $OUT
done
echo "saved to $OUT"
