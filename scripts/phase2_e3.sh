#!/bin/bash
# Phase 2, experiment E3 (proposal Section 5.3): lock cost and shared-memory scaling.
# Run on EACH node (Mac VM, Surface, EliteBook); every node uses its own cores only.
#   S1        sequential reference (same host)
#   P1, P2    T in {1, 2, 4, nproc}: P1 = omp critical per sample, P2 = lock-free epochs
# Accuracy is checked against exact Brandes when the exact file is present on this node.
# Also gives each node's sampling rate, which C3 (rate-proportional split) needs later.
#
# usage: scripts/phase2_e3.sh                 all three datasets, lambda 0.01 and 0.005
#        LAMBDAS="0.01" SEEDS="1 2 3" DATASETS="facebook" scripts/phase2_e3.sh
#        NOPUSH=1 scripts/phase2_e3.sh        keep results local, no git push
cd /opt/kadabra/src || exit 1
DATA=/opt/kadabra/data
EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase2
HOST=$(hostname)
mkdir -p "$OUTD"
LOG=$OUTD/progress_${HOST}.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

LAMBDAS=${LAMBDAS:-"0.01 0.005"}
SEEDS=${SEEDS:-"1 2 3 4 5"}
NP=$(nproc)
THREADS=$(printf "%s\n" 1 2 4 "$NP" | awk -v np="$NP" '$1 <= np' | sort -nu | tr '\n' ' ')
ALL="facebook:facebook_combined.txt:0 epinions:soc-Epinions1.txt:1 amazon:com-amazon.ungraph.txt:0"
DATASETS=${DATASETS:-"facebook epinions amazon"}

make -s || { log "build failed"; exit 1; }
log "start E3 on $HOST: nproc=$NP threads={$THREADS} lambdas={$LAMBDAS} seeds={$SEEDS}"
bash tests/run_tests_omp.sh > "$OUTD/tests_${HOST}.txt" 2>&1 \
  && log "OpenMP tests passed" || { log "OpenMP tests FAILED, see $OUTD/tests_${HOST}.txt"; exit 1; }

# pin threads to cores so runs are comparable (ignored where the OS does not allow it)
export OMP_PROC_BIND=close OMP_PLACES=cores

for ds in $ALL; do
  IFS=: read -r name file dir <<< "$ds"
  [[ " $DATASETS " == *" $name "* ]] || continue
  flag=""; [ "$dir" = 1 ] && flag="-d"
  G=$DATA/$file; OUT=$OUTD/e3_${name}_${HOST}.txt
  [ -f "$G" ] || { log "MISSING $G - skipped"; continue; }
  EX=$EXACT/$name.txt
  [ -f "$EX" ] || log "$name: no exact file at $EX, accuracy not checked (copy it from the Mac: scp)"

  run() {   # run <version> <threads> <lambda> <seed>
    OMP_NUM_THREADS=$2 ./bin/kadabra -v "$1" -g "$G" $flag -l "$3" -s "$4" -o /tmp/e3_ap_$$.txt >> "$OUT"
    [ -f "$EX" ] && python3 scripts/compare.py "$EX" /tmp/e3_ap_$$.txt --lambda "$3" --topk 10 >> "$OUT"
  }
  for L in $LAMBDAS; do
    for S in $SEEDS; do run S1 1 "$L" "$S"; done
    log "$name lambda=$L: S1 done"
    for T in $THREADS; do
      for V in P1 P2; do
        for S in $SEEDS; do run "$V" "$T" "$L" "$S"; done
      done
      log "$name lambda=$L: P1/P2 T=$T done"
    done
  done
done
rm -f /tmp/e3_ap_$$.txt

python3 scripts/summarize.py "$OUTD"/e3_*_"$HOST".txt --out "$OUTD/e3_summary_${HOST}.csv" \
  > "$OUTD/e3_table_${HOST}.txt"
cat "$OUTD/e3_table_${HOST}.txt"
log "E3 finished on $HOST"

[ -n "$NOPUSH" ] && { log "NOPUSH set: results kept in $OUTD"; exit 0; }
mkdir -p results/phase2
cp "$OUTD"/*"$HOST"* results/phase2/ 2>/dev/null   # .log files stay out (gitignored)
git add results/phase2
git commit -qm "Phase 2 E3 (P1 vs P2 shared-memory scaling) on $HOST" \
  && git pull -q --rebase && git push -q \
  && log "pushed to GitHub" \
  || log "saved locally; push later: cd /opt/kadabra/src && git pull --rebase && git push"
