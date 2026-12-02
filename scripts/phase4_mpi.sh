#!/bin/bash
# Phase 4 (run on the Mac VM = rank 0, laptops connected with connect.sh):
# hybrid MPI + OpenMP on 1, 2 and 3 machines, three graphs.
#   0. sync code to the laptops and build there (each node compiles for its own CPU)
#   1. deterministic check: H3 on 3 nodes == S1 (byte-identical counts)
#   2. references on the Mac alone: S1 and P2 (all cores)
#   3. scaling across nodes: H1 (IPDPS-style baseline), H2 (+C2), H3 (+C2+C3)
#      on Mac | Mac+Surface | Mac+HP | Mac+Surface+HP
#   4. C4: protocols allreduce / iallreduce / ibarrier on 3 nodes
#   5. check frequency: samples per epoch 1000 / 4000 / 16000 on 3 nodes
#   6. other configurations on 3 nodes: lambda 0.01, top-10, top-100
# Every node uses all its cores (threads = cores of that node).
# Output: /opt/kadabra/results/phase4/ (+ repo results/phase4/, pushed to GitHub)
cd /opt/kadabra/src || exit 1
DATA=/opt/kadabra/data; EXACT=/opt/kadabra/results/exact
OUTD=/opt/kadabra/results/phase4; HOST=$(hostname)
mkdir -p "$OUTD"; LOG=$OUTD/progress.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
SEEDS="1 2 3 4 5"; L=0.005

# hostfiles
H_ALL=$OUTD/hosts_all;  printf "localhost slots=1\nsurface slots=1\nhp slots=1\n" > $H_ALL
H_MS=$OUTD/hosts_ms;    printf "localhost slots=1\nsurface slots=1\n" > $H_MS
H_MH=$OUTD/hosts_mh;    printf "localhost slots=1\nhp slots=1\n" > $H_MH
H_M=$OUTD/hosts_m;      printf "localhost slots=1\n" > $H_M

mpi() {   # mpi <hostfile> <args...>
  local hf=$1; shift
  timeout 1800 mpirun --hostfile "$hf" -np "$(grep -c . "$hf")" --map-by ppr:1:node \
    --prtemca plm_ssh_no_tree_spawn 1 --mca btl tcp,self \
    --mca btl_tcp_if_exclude 127.0.0.0/8,192.168.5.0/24,172.17.0.0/16,172.18.0.0/16 \
    --mca btl_tcp_disable_family 6 ./bin/kadabra_mpi "$@"
}

# ---- 0. build everywhere ----
make -s && make test | tail -1 | grep -q PASSED || { log "local build/tests failed"; exit 1; }
for h in surface hp; do
  ssh $h "mkdir -p /opt/kadabra/src" && \
  scp -q -r Makefile include src scripts tests $h:/opt/kadabra/src/ && \
  ssh $h "cd /opt/kadabra/src && make -s 2>&1 | tail -3 && test -x bin/kadabra_mpi" \
    || { log "build on $h failed"; exit 1; }
done
log "code built on lima-ubuntu, surface, hp"
mpi $H_ALL -v h3 -g $DATA/facebook_combined.txt -N 1000 -s 1 > /dev/null || { log "3-node test run failed - run connect.sh"; exit 1; }
log "3-node test run ok"

run_mpi_cfg() {  # hostfile out graph flag exact  args...
  local hf=$1 OUT=$2 G=$3 flag=$4 EX=$5; shift 5
  mpi $hf -g "$G" $flag "$@" -o /tmp/p4_ap.txt >> "$OUT" 2>> "$OUTD/errors.log"
  if [[ " $* " == *" -k "* ]]; then
    K=$(echo "$*" | sed -E 's/.*-k ([0-9]+).*/\1/')
    python3 scripts/compare.py "$EX" /tmp/p4_ap.txt --topk $K >> "$OUT"
  else
    LL=$(echo "$*" | sed -E 's/.*-l ([0-9.]+).*/\1/')
    python3 scripts/compare.py "$EX" /tmp/p4_ap.txt --lambda $LL --topk 10 >> "$OUT"
  fi
}

for ds in facebook:facebook_combined.txt:0 epinions:soc-Epinions1.txt:1 amazon:com-amazon.ungraph.txt:0; do
  IFS=: read -r name file dir <<< "$ds"
  flag=""; [ "$dir" = 1 ] && flag="-d"
  G=$DATA/$file; OUT=$OUTD/${name}_${HOST}.txt; EX=$EXACT/$name.txt
  [ -f "$G" ] && [ -f "$EX" ] || { log "$name: graph or exact file missing, skipped"; continue; }

  # 1. deterministic
  ./bin/kadabra_seq -g "$G" $flag -N 50000 -s 11 -o /tmp/p4_s1.txt >> "$OUT"
  mpi $H_ALL -v h3 -g "$G" $flag -N 50000 -s 11 -o /tmp/p4_h.txt >> "$OUT"
  if cmp -s /tmp/p4_s1.txt /tmp/p4_h.txt; then r=IDENTICAL; else r=DIFFERENT; fi
  log "$name deterministic: H3 on 3 nodes vs S1 = $r"; echo "DETERMINISTIC $name H3-3nodes $r" >> "$OUT"

  # 2. references on the Mac
  for S in $SEEDS; do
    ./bin/kadabra_seq -g "$G" $flag -l $L -s $S -o /tmp/p4_ap.txt >> "$OUT"
    python3 scripts/compare.py "$EX" /tmp/p4_ap.txt --lambda $L --topk 10 >> "$OUT"
    ./bin/kadabra_omp -v p2 -g "$G" $flag -l $L -s $S -o /tmp/p4_ap.txt >> "$OUT"
    python3 scripts/compare.py "$EX" /tmp/p4_ap.txt --lambda $L --topk 10 >> "$OUT"
  done
  log "$name: S1 + P2 references done"

  # 3. scaling across nodes
  for hf in $H_M $H_MS $H_MH $H_ALL; do
    for v in h1 h2 h3; do
      for S in $SEEDS; do run_mpi_cfg $hf "$OUT" "$G" "$flag" "$EX" -v $v -l $L -s $S; done
    done
    log "$name: scaling $(basename $hf) done"
  done

  # 4. protocols (C4) on 3 nodes
  for P in allreduce iallreduce ibarrier; do
    for v in h1 h3; do
      for S in $SEEDS; do run_mpi_cfg $H_ALL "$OUT" "$G" "$flag" "$EX" -v $v -P $P -l $L -s $S; done
    done
  done
  log "$name: protocols done"

  # 5. check frequency on 3 nodes
  for C in 1000 4000 16000; do
    for v in h1 h3; do
      for S in $SEEDS; do run_mpi_cfg $H_ALL "$OUT" "$G" "$flag" "$EX" -v $v -c $C -l $L -s $S; done
    done
  done
  log "$name: check frequency done"

  # 6. other configurations on 3 nodes
  for S in $SEEDS; do run_mpi_cfg $H_ALL "$OUT" "$G" "$flag" "$EX" -v h3 -l 0.01 -s $S; done
  for K in 10 100; do
    for v in h1 h3; do
      for S in 1 2 3; do run_mpi_cfg $H_ALL "$OUT" "$G" "$flag" "$EX" -v $v -l $L -k $K -s $S; done
    done
  done
  log "$name: lambda 0.01 / top-k done"
done

python3 scripts/summarize.py "$OUTD"/*_"$HOST".txt --out "$OUTD/summary.csv" > "$OUTD/summary_table.txt"
log "all runs finished"
mkdir -p results/phase4 && cp "$OUTD"/*.txt "$OUTD"/*.csv "$OUTD"/*.log results/phase4/ 2>/dev/null
git add results/phase4 scripts/phase4_mpi.sh src include Makefile && \
  git commit -qm "Phase 4: hybrid MPI+OpenMP (H1/H2/H3, protocols, check frequency) on $HOST cluster" \
  && git pull -q --rebase && git push -q && log "pushed to GitHub" \
  || log "saved locally; push later: cd /opt/kadabra/src && git pull --rebase && git push"
