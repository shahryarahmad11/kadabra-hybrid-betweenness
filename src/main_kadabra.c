/* kadabra: KADABRA driver for the single-node versions.
 *   S1 sequential, P1 OpenMP + critical section, P2 OpenMP + lock-free epochs.
 * usage: kadabra -g graph.txt [-v S1|P1|P2] [-d] [-l lambda] [-e delta] [-k topk] [-s seed]
 *                [-c check_every] [-D det_samples] [-o scores.txt]
 * Threads for P1/P2: OMP_NUM_THREADS. Built twice: bin/kadabra (default P2) and
 * bin/kadabra_seq (default S1, same options, kept for the Phase 1 scripts). */
#include "graph.h"
#include "kadabra.h"
#include "io_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <omp.h>

#ifndef DEFAULT_VERSION
#define DEFAULT_VERSION "S1"
#endif

static void usage(void) {
    fprintf(stderr, "usage: kadabra -g graph.txt [-v S1|P1|P2] [-d directed] [-l lambda=0.01] [-e delta=0.1]\n"
                    "               [-k topk=0] [-s seed=42] [-c check_every=auto] [-D det_samples=0]\n"
                    "               [-o scores.txt]          (threads for P1/P2: OMP_NUM_THREADS)\n");
    exit(1);
}

int main(int argc, char **argv) {
    const char *gpath = NULL, *out = NULL, *ver = DEFAULT_VERSION; int directed = 0;
    kadabra_params_t p; kadabra_default_params(&p);
    int opt;
    while ((opt = getopt(argc, argv, "g:v:dl:e:k:s:c:D:o:")) != -1) {
        switch (opt) {
            case 'g': gpath = optarg; break;
            case 'v': ver = optarg; break;
            case 'D': p.det_samples = atoll(optarg); break;
            case 'd': directed = 1; break;
            case 'l': p.lambda = atof(optarg); break;
            case 'e': p.delta = atof(optarg); break;
            case 'k': p.topk = atoi(optarg); break;
            case 's': p.seed = strtoull(optarg, NULL, 10); break;
            case 'c': p.check_every = atoll(optarg); break;
            case 'o': out = optarg; break;
            default: usage();
        }
    }
    if (!gpath) usage();
    void (*run)(const graph_t *, const kadabra_params_t *, kadabra_result_t *);
    if      (!strcmp(ver, "S1")) run = kadabra_seq;
    else if (!strcmp(ver, "P1")) run = kadabra_p1;
    else if (!strcmp(ver, "P2")) run = kadabra_p2;
    else { fprintf(stderr, "unknown version %s (S1, P1 or P2)\n", ver); return 1; }

    double t0 = omp_get_wtime();
    graph_t *g = graph_load(gpath, directed);
    if (!g) return 1;
    double t_load = omp_get_wtime() - t0;

    kadabra_result_t r;
    run(g, &p, &r);

    printf("RESULT version=%s graph=%s directed=%d n=%d arcs=%lld lambda=%g delta=%g topk=%d seed=%llu "
           "vd=%lld omega=%lld pilot=%lld tau=%lld early=%d "
           "t_load=%.4f t_diam=%.4f t_pilot=%.4f t_sample=%.4f t_check=%.4f t_total=%.4f "
           "edges_visited=%llu samples_per_s=%.1f "
           "threads=%d drawn=%lld checks=%lld t_lock=%.4f t_merge=%.4f det=%lld\n",
           ver, gpath, directed, g->n, (long long)g->m, p.lambda, p.delta, p.topk,
           (unsigned long long)p.seed, (long long)r.vd_bound, (long long)r.omega,
           (long long)r.pilot, (long long)r.tau, r.stopped_early,
           t_load, r.t_diam, r.t_pilot, r.t_sample, r.t_check, r.t_total,
           (unsigned long long)r.edges_visited,
           (double)(r.pilot + r.drawn) / (r.t_pilot + r.t_sample),
           r.threads, (long long)r.drawn, (long long)r.checks, r.t_lock, r.t_merge,
           (long long)p.det_samples);
    if (out) write_scores(out, g, r.bc);
    free(r.bc); graph_free(g);
    return 0;
}
