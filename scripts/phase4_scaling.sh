#!/bin/bash
# Phase 4b: node-scaling rerun (Mac | Mac+Surface | Mac+HP | Mac+Surface+HP) with --bind-to none.
# The first Phase 4 run used Open MPI's default binding, which pins each process to one core
# when np <= 2, so the 1- and 2-machine runs used 1 thread per node. Here every node uses all cores.
cd /opt/kadabra/src || exit 1
DATA=/opt/kadabra/data; EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase4_scaling; HOST=$(hostname)
mkdir -p "$OUTD"; LOG=$OUTD/progress.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
SEEDS="1 2 3 4 5"; L=0.005

H_ALL=$OUTD/hosts_all; printf "localhost slots=1\nsurface slots=1\nhp slots=1\n" > $H_ALL
H_MS=$OUTD/hosts_ms;   printf "localhost slots=1\nsurface slots=1\n" > $H_MS
H_MH=$OUTD/hosts_mh;   printf "localhost slots=1\nhp slots=1\n" > $H_MH
H_M=$OUTD/hosts_m;     printf "localhost slots=1\n" > $H_M

mpi() {
  local hf=$1; shift
  timeout 600 mpirun --hostfile "$hf" -np "$(grep -c . "$hf")" --map-by ppr:1:node --bind-to none \
    --prtemca plm_ssh_no_tree_spawn 1 --mca btl tcp,self \
    --mca btl_tcp_if_exclude 127.0.0.0/8,192.168.5.0/24,172.17.0.0/16,172.18.0.0/16 \
    --mca btl_tcp_disable_family 6 ./bin/kadabra_mpi "$@"
}

make -s && make test | tail -1 | grep -q PASSED || { log "local build/tests failed"; exit 1; }
for h in surface hp; do
  ssh $h "mkdir -p /opt/kadabra/src" && \
  scp -q -r Makefile include src scripts tests $h:/opt/kadabra/src/ && \
  ssh $h "cd /opt/kadabra/src && make -s 2>&1 | tail -3 && test -x bin/kadabra_mpi" \
    || { log "build on $h failed"; exit 1; }
done
log "code built on lima-ubuntu, surface, hp"

for hf in $H_M $H_MS $H_MH $H_ALL; do
  ns=$(mpi $hf -v h3 -g $DATA/facebook_combined.txt -l 0.02 -s 1 -o /tmp/p4s_t.txt | grep -o 'node_samples=[^ ]*')
  log "thread check $(basename $hf): $ns"
  if [ -z "$ns" ] || echo "$ns" | grep -qE '/(1|2)T:'; then log "a node is not using all its cores - stopping"; exit 1; fi
done

run_cfg() {
  local hf=$1 OUT=$2 G=$3 flag=$4 EX=$5; shift 5
  mpi $hf -g "$G" $flag "$@" -o /tmp/p4s_ap.txt >> "$OUT" 2>> "$OUTD/errors.log"
  python3 scripts/compare.py "$EX" /tmp/p4s_ap.txt --lambda $L --topk 10 >> "$OUT"
}

for ds in facebook:facebook_combined.txt:0 epinions:soc-Epinions1.txt:1 amazon:com-amazon.ungraph.txt:0; do
  IFS=: read -r name file dir <<< "$ds"
  flag=""; [ "$dir" = 1 ] && flag="-d"
  G=$DATA/$file; OUT=$OUTD/${name}_${HOST}.txt; EX=$EXACT/$name.txt
  [ -f "$G" ] && [ -f "$EX" ] || { log "$name: graph or exact file missing, skipped"; continue; }
  for hf in $H_M $H_MS $H_MH $H_ALL; do
    for v in h1 h2 h3; do
      for S in $SEEDS; do run_cfg $hf "$OUT" "$G" "$flag" "$EX" -v $v -l $L -s $S; done
    done
    log "$name: $(basename $hf) done"
  done
done

python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" > "$OUTD/summary_table.txt"
log "all runs finished"
mkdir -p results/phase4_scaling && cp "$OUTD"/*.txt "$OUTD"/*.csv "$OUTD"/*.log results/phase4_scaling/ 2>/dev/null
git add results/phase4_scaling scripts/phase4_scaling.sh && \
  git commit -qm "Phase 4b: node scaling rerun with --bind-to none (all cores per node)" \
  && git pull -q --rebase && git push -q && log "pushed to GitHub" \
  || log "saved locally; push later: cd /opt/kadabra/src && git pull --rebase && git push"
