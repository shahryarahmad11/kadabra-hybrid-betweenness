#include "brandes.h"
#include <stdlib.h>
#include <string.h>
#include <omp.h>

void brandes(const graph_t *g, double *bc) {
    int32_t n = g->n;
    memset(bc, 0, (size_t)n * sizeof(double));
    #pragma omp parallel
    {
        int32_t *dist  = malloc((size_t)n * sizeof(int32_t));
        int32_t *order = malloc((size_t)n * sizeof(int32_t));
        double  *sigma = calloc((size_t)n, sizeof(double));
        double  *delta = calloc((size_t)n, sizeof(double));
        double  *local = calloc((size_t)n, sizeof(double));
        for (int32_t v = 0; v < n; v++) dist[v] = -1;

        #pragma omp for schedule(dynamic, 16)
        for (int32_t s = 0; s < n; s++) {
            int64_t head = 0, tail = 0;
            order[tail++] = s; dist[s] = 0; sigma[s] = 1.0;
            while (head < tail) {                       /* BFS; order doubles as queue */
                int32_t u = order[head++];
                for (int64_t e = g->out_off[u]; e < g->out_off[u + 1]; e++) {
                    int32_t w = g->out_adj[e];
                    if (dist[w] < 0) { dist[w] = dist[u] + 1; order[tail++] = w; }
                    if (dist[w] == dist[u] + 1) sigma[w] += sigma[u];
                }
            }
            for (int64_t i = tail - 1; i > 0; i--) {   /* dependency accumulation */
                int32_t w = order[i];
                double coef = (1.0 + delta[w]) / sigma[w];
                for (int64_t e = g->in_off[w]; e < g->in_off[w + 1]; e++) {
                    int32_t v = g->in_adj[e];
                    if (dist[v] == dist[w] - 1) delta[v] += sigma[v] * coef;
                }
                local[w] += delta[w];
            }
            for (int64_t i = 0; i < tail; i++) {
                int32_t v = order[i];
                dist[v] = -1; sigma[v] = 0.0; delta[v] = 0.0;
            }
        }
        #pragma omp critical
        for (int32_t v = 0; v < n; v++) bc[v] += local[v];
        free(dist); free(order); free(sigma); free(delta); free(local);
    }
    double norm = (double)n * (double)(n - 1);
    for (int32_t v = 0; v < n; v++) bc[v] /= norm;
}
