#!/bin/bash
# Silent demo for the recording: each step prints what it shows, then runs it.
cd /opt/kadabra/src || exit 1
D=../data; F=$D/facebook_combined.txt; E=$D/soc-Epinions1.txt; A=$D/com-amazon.ungraph.txt
step() { echo; echo "=================================================================="; echo " $1"; echo " $2"; echo "=================================================================="; sleep 4; }
show() { grep -oE 'version=\S+|procs=\S+|threads=\S+|bytes_per_check=\S+|t_total=\S+' | paste -sd' '; }

step "PDC-Group44, Section B - KADABRA (Paper #44)" "Betweenness centrality by adaptive sampling: C, OpenMP, hybrid MPI + OpenMP"
git log --oneline -1; gcc --version | head -1; mpirun --version | head -1; sleep 3

step "1. Compile" "One Makefile builds all binaries (each node compiles for its own CPU)"
make clean >/dev/null && make 2>&1 | grep -v -i warning | tail -2; ls bin; sleep 3

step "2. Correctness tests" "Hand-checked graphs, KADABRA within lambda, S1 = P1 = P2 = MPI byte-identical"
make test; sleep 3

step "3. Exact vs approximate (ego-Facebook)" "S0 = exact Brandes (ground truth), S1 = sequential KADABRA, then error check"
echo -n "S0: "; ./bin/brandes -g $F -o /tmp/fb_exact.txt | grep -oE 't_total=\S+'
echo -n "S1: "; ./bin/kadabra_seq -g $F -l 0.005 -o /tmp/fb_s1.txt | show
python3 scripts/compare.py /tmp/fb_exact.txt /tmp/fb_s1.txt --lambda 0.005 --topk 10; sleep 4

step "4. Directed graph + top-k mode (soc-Epinions1)" "P2 on 10 threads, top-10, compared with the exact top-10"
./bin/kadabra_omp -v p2 -t 10 -g $E -d -k 10 -o /tmp/ep_k10.txt | show
python3 scripts/compare.py ../results/exact/epinions.txt /tmp/ep_k10.txt --topk 10; sleep 4

step "5. Speed on com-Amazon (exact Brandes takes 7,231 s)" "S1 sequential -> P1 (paper's lock design) -> P2 (our lock-free design), 10 threads"
./bin/kadabra_seq -g $A -l 0.005 | show
for v in p1 p2; do ./bin/kadabra_omp -v $v -t 10 -g $A -l 0.005 | show; done; sleep 4

step "6. Deterministic mode" "Same samples in sequential and parallel runs -> output files must be identical"
./bin/kadabra_seq -g $F -N 20000 -s 7 -o /tmp/d1.txt >/dev/null
./bin/kadabra_omp -v p2 -t 10 -g $F -N 20000 -s 7 -o /tmp/d2.txt >/dev/null
cmp /tmp/d1.txt /tmp/d2.txt && echo "S1 vs P2 (10 threads): IDENTICAL"; sleep 4

step "7. Hybrid MPI + OpenMP (2 processes x 5 threads on this machine)" "H1 sends the full count vector per check; H3 sends only tracked counts"
for v in h1 h3; do mpirun -np 2 --bind-to none ./bin/kadabra_mpi -v $v -t 5 -P iallreduce -g $A -l 0.005 | show; done
echo "(3-laptop cluster results are in results/phase4 and results/phase4_scaling)"; sleep 4

step "8. Results summary (all 2,303 runs)" "Figures: results/phase5/figures   Report: report/kadabra_report.pdf"
sed -n 4,12p results/phase5/findings.md
