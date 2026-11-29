/* brandes: exact betweenness, OpenMP over sources (ground truth, S0 / S0-omp).
 * usage: brandes -g graph.txt [-d] -o exact.txt      (threads: OMP_NUM_THREADS) */
#include "graph.h"
#include "brandes.h"
#include "io_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <omp.h>

int main(int argc, char **argv) {
    const char *gpath = NULL, *out = NULL; int directed = 0, opt;
    while ((opt = getopt(argc, argv, "g:do:")) != -1) {
        if (opt == 'g') gpath = optarg;
        else if (opt == 'd') directed = 1;
        else if (opt == 'o') out = optarg;
        else { fprintf(stderr, "usage: brandes -g graph.txt [-d] [-o exact.txt]\n"); return 1; }
    }
    if (!gpath) { fprintf(stderr, "usage: brandes -g graph.txt [-d] [-o exact.txt]\n"); return 1; }
    double t0 = omp_get_wtime();
    graph_t *g = graph_load(gpath, directed);
    if (!g) return 1;
    double t1 = omp_get_wtime();
    double *bc = malloc((size_t)g->n * sizeof(double));
    brandes(g, bc);
    double t2 = omp_get_wtime();
    printf("RESULT version=S0 graph=%s directed=%d n=%d arcs=%lld threads=%d t_load=%.4f t_total=%.4f\n",
           gpath, directed, g->n, (long long)g->m, omp_get_max_threads(), t1 - t0, t2 - t1);
    if (out) write_scores(out, g, bc);
    free(bc); graph_free(g);
    return 0;
}
