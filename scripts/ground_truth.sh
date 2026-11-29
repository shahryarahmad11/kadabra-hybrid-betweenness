#!/bin/bash
# Exact Brandes on every dataset (run once, overnight, on the Mac VM with all threads).
# Results go to /opt/kadabra/results/exact/<graph>.txt
cd "$(dirname "$0")/.." || exit 1
DATA=/opt/kadabra/data
OUT=/opt/kadabra/results/exact
mkdir -p "$OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
# name  file                       directed
while read -r name file dir; do
    [ -f "$OUT/$name.txt" ] && { echo "skip $name (done)"; continue; }
    flag=""; [ "$dir" = 1 ] && flag="-d"
    echo "== $name =="
    ./bin/brandes -g "$DATA/$file" $flag -o "$OUT/$name.txt" | tee -a "$OUT/timings.log"
done << 'LIST'
facebook   facebook_combined.txt   0
epinions   soc-Epinions1.txt       1
amazon     com-amazon.ungraph.txt  0
dblp       com-dblp.ungraph.txt    0
roadpa     roadNet-PA.txt          0
LIST
