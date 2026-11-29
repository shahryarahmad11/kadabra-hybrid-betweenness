#ifndef GRAPH_H
#define GRAPH_H
#include <stdint.h>

/* Graph in CSR form.
 * Undirected: every edge is stored in both directions; in_* aliases out_*.
 * Directed:   out_* holds u->v arcs, in_* holds the reverse arcs. */
typedef struct {
    int32_t  n;          /* vertices                              */
    int64_t  m;          /* stored arcs (2 x edges if undirected) */
    int      directed;
    int64_t *out_off;    /* n+1 offsets */
    int32_t *out_adj;
    int64_t *in_off;
    int32_t *in_adj;
    int64_t *orig_id;    /* internal id -> id in the input file */
} graph_t;

graph_t *graph_load(const char *path, int directed);
void     graph_free(graph_t *g);

static inline int64_t out_deg(const graph_t *g, int32_t v) { return g->out_off[v+1] - g->out_off[v]; }
static inline int64_t in_deg (const graph_t *g, int32_t v) { return g->in_off[v+1]  - g->in_off[v]; }

#endif
