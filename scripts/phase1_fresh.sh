#!/bin/bash
# Phase 1, everything from scratch on the Mac VM:
#   S0  exact Brandes, 10 threads -> exact values + time
#   S1  sequential KADABRA, lambda 0.01 / 0.005 x 5 seeds, top-10 / top-100 x 3 seeds
#   S0  serial Brandes (1 thread) timings, run last because Amazon takes hours
# Then summary tables, copy into the repo and push to GitHub.
cd /opt/kadabra/src || exit 1
DATA=/opt/kadabra/data
EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase1
HOST=$(hostname)
mkdir -p "$EXACT" "$OUTD"
LOG=$OUTD/progress.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

make -s || { log "build failed"; exit 1; }
log "start on $HOST"

DATASETS="facebook:facebook_combined.txt:0 epinions:soc-Epinions1.txt:1 amazon:com-amazon.ungraph.txt:0"

# ---- S0 (10 threads) + S1 per dataset ----
for ds in $DATASETS; do
  IFS=: read -r name file dir <<< "$ds"
  flag=""; [ "$dir" = 1 ] && flag="-d"
  G=$DATA/$file; OUT=$OUTD/${name}_${HOST}.txt
  [ -f "$G" ] || { log "MISSING $G - skipped"; continue; }

  log "$name: S0 exact Brandes, 10 threads ..."
  OMP_NUM_THREADS=10 ./bin/brandes -g "$G" $flag -o "$EXACT/$name.txt" | tee -a "$OUT"
  log "$name: S0 done"

  for L in 0.01 0.005; do
    for S in 1 2 3 4 5; do
      ./bin/kadabra_seq -g "$G" $flag -l $L -s $S -o /tmp/p1_ap.txt >> "$OUT"
      python3 scripts/compare.py "$EXACT/$name.txt" /tmp/p1_ap.txt --lambda $L --topk 10 >> "$OUT"
    done
    log "$name: S1 lambda=$L done"
  done
  for K in 10 100; do
    for S in 1 2 3; do
      ./bin/kadabra_seq -g "$G" $flag -l 0.005 -k $K -s $S -o /tmp/p1_ap.txt >> "$OUT"
      python3 scripts/compare.py "$EXACT/$name.txt" /tmp/p1_ap.txt --topk $K >> "$OUT"
    done
    log "$name: S1 top-$K done"
  done
done

# ---- summaries (S0 10-thread + S1) ----
python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" > "$OUTD/summary_table.txt"
log "S0 (10 threads) + S1 finished; summary written"

# ---- S0 serial (1 thread) timings, slowest part ----
S0OUT=$OUTD/s0serial_${HOST}.txt
for ds in $DATASETS; do
  IFS=: read -r name file dir <<< "$ds"
  flag=""; [ "$dir" = 1 ] && flag="-d"
  log "$name: S0 serial (1 thread) ..."
  OMP_NUM_THREADS=1 ./bin/brandes -g "$DATA/$file" $flag >> "$S0OUT"
  log "$name: S0 serial done"
done
python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" > "$OUTD/summary_table.txt"
log "all runs finished"

# ---- save to the repo and GitHub ----
mkdir -p results/phase1
cp "$OUTD"/* results/phase1/
git add results/phase1 scripts/phase1_fresh.sh
git commit -qm "Phase 1 fresh run on $HOST: S0 (1 and 10 threads) + S1, three datasets" \
  && git pull -q --rebase && git push -q \
  && log "pushed to GitHub" \
  || log "saved locally; push later: cd /opt/kadabra/src && git pull --rebase && git push"
