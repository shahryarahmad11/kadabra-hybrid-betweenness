# Hybrid MPI + OpenMP KADABRA

Parallel and distributed approximation of betweenness centrality based on
**KADABRA** (Borassi and Natale, ESA 2016), implemented from scratch in C for a
heterogeneous three-laptop cluster.

CS3006 Parallel and Distributed Computing, FAST-NUCES Islamabad, Fall 2026.
PDC-Group44, Section B: Shahryar Ahmad (22i-0939), Abdur Rehman Ahmed (22i-0988),
Furqan Jahangir (21i-1372).

## Scope
- Exact Brandes betweenness (ground truth)
- Sequential KADABRA: absolute-error mode and top-k mode
- Balanced bidirectional BFS sampling on directed and undirected graphs
- OpenMP sampling with private padded frames and epochs
- Hybrid MPI + OpenMP with a communication-reduced stop check,
  rate-proportional work split, and a comparison of MPI collectives

## Layout
- `src/`, `include/`: C sources and headers
- `scripts/`: build, experiment and plotting scripts
- `cluster/`: cluster discovery (`connect.sh`) and MPI launch script (`run.sh`)
- `results/`: summarised measurements (raw logs are not committed)
- `report/`: figures and report material

## Cluster
Three machines on the same Wi-Fi: MacBook M2 Pro (Ubuntu VM, rank 0),
Surface Laptop 3 (WSL) and HP EliteBook 840 G3 (WSL), all on Ubuntu 26.04 with
Open MPI 5.0.10. On rank 0, `cluster/connect.sh` finds the laptops on the
network, writes the hostfile and runs a test job.

## Build
    make            # each node compiles its own binary (ARM and x86 nodes)
    make test       # hand-checked graphs + OpenMP tests (T5, T6, accuracy)

## Versions
| ID | Binary / flag | What it is |
|----|---------------|------------|
| S0 | `bin/brandes` | exact Brandes, OpenMP over sources (ground truth) |
| S1 | `bin/kadabra -v S1` (or `bin/kadabra_seq`) | sequential KADABRA |
| P1 | `bin/kadabra -v P1` | OpenMP, shared counts under `omp critical` (as the original code) |
| P2 | `bin/kadabra -v P2` | OpenMP, private padded frames + epoch merge by thread 0, no locks |

Threads for P1/P2 come from `OMP_NUM_THREADS`. `-D N` is the deterministic mode used by
test T5: exactly N samples after the pilot, sample k always on the same RNG stream, so S1,
P1 and P2 must write byte-identical score files for any thread count.

    OMP_NUM_THREADS=4 ./bin/kadabra -v P2 -g data/com-amazon.ungraph.txt -l 0.005 -o out.txt
    scripts/phase2_e3.sh        # experiment E3 on this node (P1 vs P2, T = 1, 2, 4, nproc)

## Attribution
- M. Borassi and E. Natale, "KADABRA is an ADaptive Algorithm for Betweenness via
  Random Approximation", ESA 2016; ACM JEA 2019. Reference code:
  https://github.com/natema/kadabra (used only as the baseline, not copied).
- A. van der Grinten, E. Angriman and H. Meyerhenke, Euro-Par 2019 (NetworKit).
- A. van der Grinten and H. Meyerhenke, IPDPS 2020.
- U. Brandes, "A faster algorithm for betweenness centrality", 2001.
- Datasets: SNAP, J. Leskovec and A. Krevl, https://snap.stanford.edu/data
