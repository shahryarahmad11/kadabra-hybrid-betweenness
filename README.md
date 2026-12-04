# Hybrid MPI + OpenMP KADABRA

Parallel and distributed approximation of betweenness centrality based on
**KADABRA** (Borassi and Natale, ESA 2016), implemented from scratch in C and
evaluated on a heterogeneous cluster of three laptops.

CS3006 Parallel and Distributed Computing, FAST-NUCES Islamabad, Fall 2026.
PDC-Group44, Section B: Shahryar Ahmad (22i-0939), Abdur Rehman Ahmed (22i-0988),
Furqan Jahangir (21i-1372).

## What is implemented
- **Exact Brandes** betweenness (ground truth), OpenMP over sources.
- **Sequential KADABRA**: sample-size bound ω from the vertex-diameter bound, pilot
  phase, per-vertex δ allocation, adaptive stopping with the authors' f/g error
  bounds, **absolute-error mode** and **top-k mode**.
- **Balanced bidirectional BFS sampler** on **undirected and directed** graphs
  (directed graphs keep separate out- and in-CSR arrays).
- **OpenMP**: P1 (shared counts under a lock, as in the authors' code) and P2
  (private padded frames, asynchronous double-frame epochs, no barrier).
- **Hybrid MPI + OpenMP**: H1 (IPDPS-2020-style baseline), H2 (+C2: small stopping
  check on tracked vertices), H3 (+C3: quotas proportional to measured node speed),
  three collective protocols (C4) and a configurable check frequency.
- **Deterministic mode** (`-N`): sample *i* always uses RNG stream (seed, *i*), so S1,
  P1, P2 and H1–H3 write byte-identical score files for any thread or node count.

## Versions
| ID | Binary | What it is |
|----|--------|------------|
| S0 | `bin/brandes` | exact Brandes (ground truth) |
| S1 | `bin/kadabra_seq` | sequential KADABRA |
| P1 | `bin/kadabra_omp -v p1` | OpenMP, shared counts under `omp critical` |
| P2 | `bin/kadabra_omp -v p2` | OpenMP, private frames + asynchronous epochs (Euro-Par 2019 design) |
| H1 | `bin/kadabra_mpi -v h1` | MPI+OpenMP, equal split, full count vector per check |
| H2 | `bin/kadabra_mpi -v h2` | H1 + C2: reduce only ≈2√m tracked vertices + per-node maxima |
| H3 | `bin/kadabra_mpi -v h3` | H2 + C3: per-node quotas from pilot sampling rates |

### Flags
| Flag | Meaning | Default |
|------|---------|---------|
| `-g file` | SNAP edge list | required |
| `-d` | treat the graph as directed | undirected |
| `-l λ` | absolute error | 0.01 |
| `-e δ` | failure probability | 0.1 |
| `-k K` | top-k mode (0 = absolute mode) | 0 |
| `-s seed` | RNG seed | 42 |
| `-c n` | samples between stopping checks (epoch size) | chosen from ω |
| `-N n` | deterministic mode: exactly n samples | off |
| `-o file` | write scores (`vertex score` per line) | none |
| `-t T` | threads (`kadabra_omp`, `kadabra_mpi`) | all cores |
| `-P p` | `allreduce`, `iallreduce` or `ibarrier` (`kadabra_mpi` only) | `ibarrier` |
| `-v` | version (`p1`/`p2` or `h1`/`h2`/`h3`) | – |

`brandes` takes only `-g`, `-d` and `-o`. Every run prints one `RESULT key=value ...`
line (ω, τ, timings, samples/s, bytes per check, per-node samples) that the scripts parse.

## Dependencies
- Linux (tested on Ubuntu 26.04, in a VM and on WSL 2)
- GCC with OpenMP (tested 15.2.0) and GNU Make
- Open MPI with `mpicc`/`mpirun` (tested 5.0.10):
  `sudo apt install build-essential openmpi-bin libopenmpi-dev`
- Python 3 for `compare.py` / `summarize.py`; pandas and matplotlib for `phase5_analysis.py`
- For multi-machine runs: passwordless SSH from rank 0 to every node and the same path
  (`/opt/kadabra/src`) on all nodes

## Build and test
    make            # builds bin/{brandes,kadabra_seq,kadabra_omp,kadabra_mpi}
    make test       # hand-checked graphs, KADABRA within λ, S1 = P1 = P2, MPI determinism

Compile flags: `-O3 -fopenmp -std=gnu11 -Wall -Wextra` plus `-mcpu=native` (ARM) or
`-march=native` (x86); each node compiles its own binaries. `make test` must end with
`ALL TESTS PASSED`.

## Input format
SNAP-style edge list: one edge `u v` per line (whitespace-separated integer ids, any range).
Lines starting with `#` or `%` are skipped, as are self-loops and duplicate edges; ids are
relabelled internally and the output uses the original ids. Without `-d` every edge is
undirected. Small test graphs are in `tests/` (e.g. `tests/path5.txt`) with hand-computed
scores in `tests/expected.txt`.

## Expected output
- Score file (`-o`): one line per vertex, `original_id score`, score normalised by n(n−1),
  e.g. `0 1.4623347487e-01` (ego-Facebook, vertex 0).
- Standard output: one line
  `RESULT version=... n=... arcs=... lambda=... omega=... tau=... t_total=... samples_per_s=...`.
- `scripts/compare.py exact.txt approx.txt --lambda L --topk K` prints
  `COMPARE n=... max_abs_err=... mean_abs_err=... within_lambda=1 topk=K topk_overlap=x/K`.
- Example: `./bin/brandes -g tests/path5.txt -o out.txt` on the path 0–1–2–3–4 writes the
  scores 0, 0.3, 0.4, 0.3, 0.

## Reproduction steps
1. Download the three graphs from SNAP into `/opt/kadabra/data/`
   (`facebook_combined.txt`, `soc-Epinions1.txt`, `com-amazon.ungraph.txt`).
2. `make && make test`.
3. Ground truth: `scripts/ground_truth.sh` (writes `results/exact/`; com-Amazon takes about
   25 minutes on 10 threads).
4. Single machine: `scripts/phase1_full.sh`, then `scripts/phase3_omp.sh`.
5. Cluster: connect the nodes (`cluster/connect.sh` writes the SSH config and hostfile), then
   run `scripts/phase4_mpi.sh` and `scripts/phase4_scaling.sh` on rank 0.
6. Analysis: `python3 scripts/phase5_analysis.py` (figures, tables and `findings.md` in
   `results/phase5/`).
7. Report: `cd report && latexmk -pdf kadabra_report.tex`.

### Examples
    ./bin/brandes -g data/soc-Epinions1.txt -d -o exact.txt
    ./bin/kadabra_seq -g data/com-amazon.ungraph.txt -l 0.005 -o s1.txt
    ./bin/kadabra_omp -v p2 -t 10 -g data/soc-Epinions1.txt -d -k 100 -o top100.txt
    python3 scripts/compare.py exact.txt s1.txt --lambda 0.005 --topk 10

    mpirun --hostfile hosts -np 3 --map-by ppr:1:node --bind-to none \
      --prtemca plm_ssh_no_tree_spawn 1 --mca btl tcp,self --mca btl_tcp_disable_family 6 \
      --mca btl_tcp_if_exclude 127.0.0.0/8,192.168.5.0/24,172.17.0.0/16,172.18.0.0/16 \
      ./bin/kadabra_mpi -v h3 -P iallreduce -g data/com-amazon.ungraph.txt -l 0.005

`--bind-to none` matters: with np ≤ 2 Open MPI binds each process to a single core by default.

## Datasets (SNAP)
| Graph | Type | n | arcs stored | ω at λ = 0.005 |
|-------|------|---|-------------|----------------|
| ego-Facebook | undirected | 4,039 | 176,468 | 139,915 |
| soc-Epinions1 | directed | 75,879 | 508,837 | 399,915 |
| com-Amazon | undirected | 334,863 | 1,851,744 | 179,915 |

Undirected graphs store both arc directions. Edge lists go in `/opt/kadabra/data/` (not committed).

## Cluster
| Node | Cores used | OS |
|------|-----------|----|
| MacBook Pro, Apple M2 Pro, 6 performance + 4 efficiency cores (rank 0) | 10 | Ubuntu 26.04 in a Lima VM, bridged network |
| Microsoft Surface Laptop 3, Intel, 4 cores | 4 | Ubuntu on WSL 2 |
| HP EliteBook 840 G3, Intel, 2 cores / 4 threads | 4 | Ubuntu on WSL 2 |

Open MPI 5.0.10, GCC 15.2, TCP over Wi-Fi (phone hotspot for Phase 4, router Wi-Fi for
Phase 4b). `cluster/connect.sh` finds the laptops, writes the hostfile and runs a test
job; `cluster/run.sh` wraps `mpirun`.

## Experiments
| Phase | Script | Output | Content |
|-------|--------|--------|---------|
| 1 | `scripts/phase1_full.sh`, `scripts/ground_truth.sh` | `results/phase1/`, `results/exact/` | S0 exact (1 and 10 threads), S1 baseline |
| – | `scripts/bench_facebook.sh` | `results/facebook/` | single-core rate of each machine |
| 2 | `scripts/phase2_e3.sh` | `results/phase2/` | independent P1 vs P2 check (E3) |
| 3 | `scripts/phase3_omp.sh` | `results/phase3/` | S1, P1, P2 at T = 1–10; λ 0.01 / 0.005; top-10 / top-100; 5 seeds |
| 3 (old) | – | `results/phase3_barrier_p2/` | first P2 design (barrier per epoch), kept for comparison |
| 4 | `scripts/phase4_mpi.sh` | `results/phase4/` | H1/H2/H3 on 3 machines, protocols, check frequency, top-k |
| 4b | `scripts/phase4_scaling.sh` | `results/phase4_scaling/` | 1 → 3 machine scaling with `--bind-to none` |
| 5 | `scripts/phase5_analysis.py` | `results/phase5/` | all figures (PDF/PNG), LaTeX tables, `findings.md` |

The 1- and 2-machine runs in `results/phase4/` used one thread per node (Open MPI's
default core binding) and are superseded by `results/phase4_scaling/`. One of the 180
Phase 4b runs was lost to a Wi-Fi drop.

Reproduce the analysis with `python3 scripts/phase5_analysis.py` (needs pandas and matplotlib).

## Main results (λ = 0.005, δ = 0.1, medians)
- **Accuracy:** all 1,424 absolute-error runs are within λ of exact Brandes (worst 0.84 λ).
  Deterministic mode is byte-identical across S1, P1, P2 and H3 on all three graphs.
- **Exact vs approximate (Mac):** com-Amazon 7,231 s (Brandes, 1 thread) → 8.3 s (S1) →
  1.99 s (P2, 10 threads); soc-Epinions1 133 s → 0.41 s → 0.074 s. On the small
  ego-Facebook graph exact Brandes (1.6 s) is faster than sequential KADABRA (2.7 s).
- **OpenMP:** speedup over S1 at 10 threads of about 7.2× (Facebook), 5.5–5.9×
  (Epinions) and 4.1× (Amazon, memory-bound; efficiency cores beyond 6 threads).
  Removing the lock (P2) gives 1.53–1.57× in top-k mode on Epinions.
- **MPI:** C2 shrinks the stopping-check message 123× on Amazon (2.6 MB → 21 KB) and
  makes H2 3.4× faster than H1 on three machines. Iallreduce is the best protocol in
  5 of 6 cases; blocking Allreduce is up to about 90× slower than the best protocol.
- **Best configuration:** a single node with P2 (Amazon, 1.99 s) or P1 (Epinions, 0.069 s);
  on Facebook, H3 with Iallreduce on three machines (0.34 s). Over Wi-Fi, adding the two
  laptops does not beat the Mac alone; the optimisations cut that penalty on Amazon from
  5.4× (H1) to 1.6× (H2).

Figures, tables and the full list of findings: `results/phase5/`.

## Repository layout
- `src/`, `include/`: C sources and headers
- `tests/`: small graphs with hand-checked scores and the test scripts
- `scripts/`: experiment drivers, `compare.py`, `summarize.py`, `phase5_analysis.py`
- `cluster/`: `connect.sh`, `run.sh`
- `results/`: raw `RESULT` logs, summaries and the Phase 5 analysis
- `report/`: LaTeX report (`kadabra_report.tex`, `kadabra_report.pdf`, figures)

## Attribution
- M. Borassi and E. Natale, "KADABRA is an ADaptive Algorithm for Betweenness via
  Random Approximation", ESA 2016; ACM JEA 2019. Reference code:
  https://github.com/natema/kadabra (design baseline and reported numbers; not copied).
- A. van der Grinten, E. Angriman and H. Meyerhenke, "Parallel Adaptive Sampling with
  Almost No Synchronization", Euro-Par 2019 (design of P2; implemented by F. Jahangir).
- A. van der Grinten and H. Meyerhenke, "Scaling Betweenness Approximation to Billions
  of Edges by MPI-based Adaptive Sampling", IPDPS 2020 (design of H1).
- U. Brandes, "A faster algorithm for betweenness centrality", J. Math. Sociology, 2001.
- Datasets: J. Leskovec and A. Krevl, SNAP, https://snap.stanford.edu/data
