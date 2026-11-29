#!/bin/bash
# Phase 1 full run (Mac VM, unattended): exact Brandes + sequential KADABRA on every dataset.
# Raw output : /opt/kadabra/results/phase1/<graph>_<host>.txt
# Exact bc   : /opt/kadabra/results/exact/<graph>.txt   (computed once, reused)
# Summary    : /opt/kadabra/results/phase1/summary.csv + summary_medians.csv
# At the end the summaries are copied into the repo (results/phase1/) and pushed.
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
DATA=/opt/kadabra/data
EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase1
HOST=$(hostname)
mkdir -p "$EXACT" "$OUTD"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
SEEDS="1 2 3 4 5"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUTD/progress.log"; }

make -s || { log "build failed"; exit 1; }
log "start on $HOST, Brandes threads=$OMP_NUM_THREADS"

# name      file                     directed  lambdas          topk values
while read -r name file dir lambdas topks; do
    [ -z "$name" ] && continue
    flag=""; [ "$dir" = 1 ] && flag="-d"
    G="$DATA/$file"; OUT="$OUTD/${name}_${HOST}.txt"
    [ -f "$G" ] || { log "MISSING $G - skipped"; continue; }

    if [ ! -s "$EXACT/$name.txt" ]; then
        log "$name: exact Brandes ..."
        ./bin/brandes -g "$G" $flag -o "$EXACT/$name.txt" | tee -a "$OUT" "$EXACT/timings.log"
        log "$name: exact done"
    else
        log "$name: exact already present, reused"
    fi

    for L in ${lambdas//,/ }; do
        for S in $SEEDS; do
            ./bin/kadabra_seq -g "$G" $flag -l "$L" -s "$S" -o /tmp/p1_ap.txt >> "$OUT"
            python3 scripts/compare.py "$EXACT/$name.txt" /tmp/p1_ap.txt --lambda "$L" --topk 10 >> "$OUT"
        done
        log "$name: S1 lambda=$L done"
    done
    for K in ${topks//,/ }; do
        L=${lambdas##*,}
        for S in 1 2 3; do
            ./bin/kadabra_seq -g "$G" $flag -l "$L" -k "$K" -s "$S" -o /tmp/p1_ap.txt >> "$OUT"
            python3 scripts/compare.py "$EXACT/$name.txt" /tmp/p1_ap.txt --topk "$K" >> "$OUT"
        done
        log "$name: S1 top-$K done"
    done
done << 'LIST'
facebook   facebook_combined.txt   0  0.01,0.005  10,100
epinions   soc-Epinions1.txt       1  0.01,0.005  10,100
amazon     com-amazon.ungraph.txt  0  0.01,0.005  10,100
LIST

python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" | tee "$OUTD/summary_table.txt"
log "all runs finished"

# keep a copy in the repo and push (raw files are small text)
mkdir -p "$REPO/results/phase1"
cp "$OUTD"/*.txt "$OUTD"/*.csv "$OUTD/progress.log" "$REPO/results/phase1/" 2>/dev/null
cp "$EXACT/timings.log" "$REPO/results/phase1/exact_timings.log" 2>/dev/null
cd "$REPO" && git add results/phase1 && git commit -qm "Phase 1 full results on $HOST" \
  && (git pull -q --rebase && git push -q && log "results pushed to GitHub") \
  || log "results saved locally; push manually with: cd $REPO && git pull --rebase && git push"
