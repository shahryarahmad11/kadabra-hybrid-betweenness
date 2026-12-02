#!/bin/bash
# Phase 3 (Mac VM only), FULL matrix on all 3 complete graphs:
#   versions  S1 (1 thread), P1 and P2 at T = 1 2 4 6 8 10
#   configs   lambda=0.01, lambda=0.005, top-10, top-100 (lambda 0.005)
#   seeds     1..5, every run checked against exact Brandes on ALL vertices
#   plus      deterministic check: S1 == P1 == P2 (byte-identical counts)
cd /opt/kadabra/src || exit 1
DATA=/opt/kadabra/data
EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase3
HOST=$(hostname)
mkdir -p "$OUTD"; LOG=$OUTD/progress.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
THREADS="1 2 4 6 8 10"
SEEDS="1 2 3 4 5"
CONFIGS="l0.01 l0.005 k10 k100"

make -s && make test | tail -1 | grep -q PASSED || { log "build/tests failed"; exit 1; }
log "start on $HOST ($(nproc) cores)"

run_cfg() {   # $1 = command prefix, $2 = config, $3 = seed, $4 = graph, $5 = flag, $6 = exact, $7 = out
  local cmd=$1 cfg=$2 S=$3 G=$4 flag=$5 EX=$6 OUT=$7
  case $cfg in
    l*) L=${cfg#l}
        $cmd -g "$G" $flag -l $L -s $S -o /tmp/p3_ap.txt >> "$OUT"
        python3 scripts/compare.py "$EX" /tmp/p3_ap.txt --lambda $L --topk 10 >> "$OUT" ;;
    k*) K=${cfg#k}
        $cmd -g "$G" $flag -l 0.005 -k $K -s $S -o /tmp/p3_ap.txt >> "$OUT"
        python3 scripts/compare.py "$EX" /tmp/p3_ap.txt --topk $K >> "$OUT" ;;
  esac
}

for ds in facebook:facebook_combined.txt:0 epinions:soc-Epinions1.txt:1 amazon:com-amazon.ungraph.txt:0; do
  IFS=: read -r name file dir <<< "$ds"
  flag=""; [ "$dir" = 1 ] && flag="-d"
  G=$DATA/$file; OUT=$OUTD/${name}_${HOST}.txt; EX=$EXACT/$name.txt
  [ -f "$G" ] && [ -f "$EX" ] || { log "$name: graph or exact file missing, skipped"; continue; }

  ./bin/kadabra_seq -g "$G" $flag -N 50000 -s 11 -o /tmp/p3_s1.txt >> "$OUT"
  res="$name deterministic:"
  for v in p1 p2; do
    ./bin/kadabra_omp -v $v -t 10 -g "$G" $flag -N 50000 -s 11 -o /tmp/p3_p.txt >> "$OUT"
    if cmp -s /tmp/p3_s1.txt /tmp/p3_p.txt; then res="$res $v=IDENTICAL"; else res="$res $v=DIFFERENT"; fi
  done
  log "$res"; echo "DETERMINISTIC $res" >> "$OUT"

  for cfg in $CONFIGS; do
    for S in $SEEDS; do run_cfg "./bin/kadabra_seq" $cfg $S "$G" "$flag" "$EX" "$OUT"; done
  done
  log "$name: S1 all configs done"

  for v in p1 p2; do
    for T in $THREADS; do
      for cfg in $CONFIGS; do
        for S in $SEEDS; do run_cfg "./bin/kadabra_omp -v $v -t $T" $cfg $S "$G" "$flag" "$EX" "$OUT"; done
      done
      log "$name: $v T=$T all configs done"
    done
  done
done

python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" > "$OUTD/summary_table.txt"
log "all runs finished"

mkdir -p results/phase3 && cp "$OUTD"/* results/phase3/
git add results/phase3 scripts/phase3_omp.sh && git commit -qm "Phase 3 full OpenMP matrix on $HOST" \
  && git pull -q --rebase && git push -q && log "pushed to GitHub" \
  || log "saved locally; push later: cd /opt/kadabra/src && git pull --rebase && git push"
