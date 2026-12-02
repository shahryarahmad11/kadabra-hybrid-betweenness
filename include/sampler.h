#ifndef SAMPLER_H
#define SAMPLER_H
#include <stdint.h>
#include "graph.h"
#include "rng.h"

/* Samples one uniformly random shortest path between a uniformly random pair (s,t), s != t,
 * using a balanced bidirectional BFS (KADABRA, Borassi & Natale 2016, Sec. 5).
 * Works for directed graphs (forward BFS from s on out-arcs, backward BFS from t on in-arcs)
 * and undirected graphs (both sides use the same adjacency). One sampler per thread. */
typedef struct {
    const graph_t *g;
    int32_t *dist_s, *dist_t;       /* -1 = not reached */
    double  *sig_s,  *sig_t;        /* shortest-path counts from s / to t */
    int32_t *touched;  int64_t ntouched;
    int32_t *fs, *ft, *nxt;         /* frontiers */
    int32_t *cut_u, *cut_w; double *cut_wt; int64_t ncut, cut_cap;
    int32_t *path; int32_t path_len;   /* interior vertices of the sampled path */
    rng_t    rng;
    uint64_t edges_visited;         /* statistics */
} sampler_t;

sampler_t *sampler_new(const graph_t *g, uint64_t seed, uint64_t stream);
void       sampler_free(sampler_t *S);

/* Draws one sample. Afterwards S->path[0..path_len) holds the interior vertices
 * (empty if t is unreachable from s or s,t are adjacent). Returns path_len. */
int32_t    sampler_sample(sampler_t *S);

/* Deterministic mode: sample number idx always uses the same random stream,
 * whichever thread or machine draws it. */
static inline void sampler_reseed(sampler_t *S, uint64_t seed, uint64_t idx) {
    rng_seed(&S->rng, seed, idx + 1);
}

/* Same, but for a given pair (used by deterministic mode and tests). */
int32_t    sampler_sample_pair(sampler_t *S, int32_t s, int32_t t);
#endif
