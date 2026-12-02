/* kadabra_omp: OpenMP KADABRA, -v p1 (shared array + lock, as original) or -v p2 (private frames + epochs).
 * usage: kadabra_omp -v p1|p2 -t threads -g graph.txt [-d] [-l lambda] [-e delta] [-k topk] [-s seed]
 *                    [-c check_every] [-o scores.txt] [-N fixed_samples] */
#include "graph.h"
#include "kadabra.h"
#include "io_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <omp.h>

static void usage(void) {
    fprintf(stderr, "usage: kadabra_omp -v p1|p2 -t threads -g graph.txt [-d directed] [-l lambda=0.01] [-e delta=0.1]\n"
                    "                   [-k topk=0] [-s seed=42] [-c check_every=auto] [-o scores.txt]\n"
                    "                   [-N samples: deterministic mode, fixed sample set]\n");
    exit(1);
}

int main(int argc, char **argv) {
    const char *gpath = NULL, *out = NULL, *ver = "p2"; int directed = 0;
    kadabra_params_t p; kadabra_default_params(&p);
    int opt;
    while ((opt = getopt(argc, argv, "g:dl:e:k:s:c:o:N:v:t:")) != -1) {
        switch (opt) {
            case 'g': gpath = optarg; break;
            case 'd': directed = 1; break;
            case 'l': p.lambda = atof(optarg); break;
            case 'e': p.delta = atof(optarg); break;
            case 'k': p.topk = atoi(optarg); break;
            case 's': p.seed = strtoull(optarg, NULL, 10); break;
            case 'c': p.check_every = atoll(optarg); break;
            case 'o': out = optarg; break;
            case 'N': p.fixed_samples = atoll(optarg); break;
            case 'v': ver = optarg; break;
            case 't': p.threads = atoi(optarg); break;
            default: usage();
        }
    }
    if (!gpath) usage();

    double t0 = omp_get_wtime();
    graph_t *g = graph_load(gpath, directed);
    if (!g) return 1;
    double t_load = omp_get_wtime() - t0;

    kadabra_result_t r;
    if (p.threads <= 0) p.threads = omp_get_max_threads();
    int is_p1 = (ver[0] == 'p' || ver[0] == 'P') && ver[1] == '1';
    if (is_p1) kadabra_omp_p1(g, &p, &r); else kadabra_omp_p2(g, &p, &r);
    char vname[16];
    snprintf(vname, sizeof vname, "%s%s", is_p1 ? "P1" : "P2", p.fixed_samples > 0 ? "-det" : "");

    printf("RESULT version=%s threads=%d graph=%s directed=%d n=%d arcs=%lld lambda=%g delta=%g topk=%d seed=%llu "
           "vd=%lld omega=%lld pilot=%lld tau=%lld early=%d "
           "t_load=%.4f t_diam=%.4f t_pilot=%.4f t_sample=%.4f t_check=%.4f t_total=%.4f "
           "edges_visited=%llu samples_per_s=%.1f\n",
           vname, p.threads, gpath, directed, g->n, (long long)g->m, p.lambda, p.delta, p.topk,
           (unsigned long long)p.seed, (long long)r.vd_bound, (long long)r.omega,
           (long long)r.pilot, (long long)r.tau, r.stopped_early,
           t_load, r.t_diam, r.t_pilot, r.t_sample, r.t_check, r.t_total,
           (unsigned long long)r.edges_visited,
           (double)(r.pilot + r.tau) / (r.t_pilot + r.t_sample));
    if (out) write_scores(out, g, r.bc);
    free(r.bc); graph_free(g);
    return 0;
}
