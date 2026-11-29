/* SNAP edge-list loader -> CSR. Skips comment lines (#, %), self loops and duplicate edges. */
#include "graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *xmalloc(size_t sz) {
    void *p = malloc(sz ? sz : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", sz); exit(1); }
    return p;
}

static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* Build CSR from arc list (src[i] -> dst[i]); sorts and deduplicates each row. */
static void build_csr(int32_t n, int64_t na, const int32_t *src, const int32_t *dst,
                      int64_t **off_out, int32_t **adj_out, int64_t *m_out) {
    int64_t *off = calloc((size_t)n + 1, sizeof(int64_t));
    for (int64_t i = 0; i < na; i++) off[src[i] + 1]++;
    for (int32_t v = 0; v < n; v++) off[v + 1] += off[v];
    int32_t *adj = xmalloc((size_t)na * sizeof(int32_t));
    int64_t *pos = xmalloc((size_t)n * sizeof(int64_t));
    memcpy(pos, off, (size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < na; i++) adj[pos[src[i]]++] = dst[i];
    free(pos);
    /* sort + dedupe rows, compacting in place */
    int64_t w = 0;
    for (int32_t v = 0; v < n; v++) {
        int64_t b = off[v], e = off[v + 1];
        qsort(adj + b, (size_t)(e - b), sizeof(int32_t), cmp_i32);
        off[v] = w;
        for (int64_t i = b; i < e; i++)
            if (i == b || adj[i] != adj[i - 1]) adj[w++] = adj[i];
    }
    off[n] = w;
    *off_out = off;
    *adj_out = realloc(adj, (size_t)(w ? w : 1) * sizeof(int32_t));
    *m_out = w;
}

graph_t *graph_load(const char *path, int directed) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return NULL; }

    int64_t cap = 1 << 20, ne = 0, maxid = -1;
    int64_t *eu = xmalloc((size_t)cap * sizeof(int64_t));
    int64_t *ev = xmalloc((size_t)cap * sizeof(int64_t));
    char *line = NULL; size_t lcap = 0;
    while (getline(&line, &lcap, f) > 0) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '%' || *p == '\n' || *p == '\r' || *p == 0) continue;
        char *q;
        long long a = strtoll(p, &q, 10); if (q == p) continue; p = q;
        long long b = strtoll(p, &q, 10); if (q == p) continue;
        if (a < 0 || b < 0) continue;
        if (ne == cap) {
            cap *= 2;
            eu = realloc(eu, (size_t)cap * sizeof(int64_t));
            ev = realloc(ev, (size_t)cap * sizeof(int64_t));
            if (!eu || !ev) { fprintf(stderr, "out of memory\n"); exit(1); }
        }
        eu[ne] = a; ev[ne] = b; ne++;
        if (a > maxid) maxid = a;
        if (b > maxid) maxid = b;
    }
    free(line); fclose(f);
    if (ne == 0) { fprintf(stderr, "%s: no edges read\n", path); return NULL; }

    /* compact ids: only vertices that appear in an edge get an internal id */
    int32_t *map = xmalloc((size_t)(maxid + 1) * sizeof(int32_t));
    for (int64_t i = 0; i <= maxid; i++) map[i] = -1;
    int32_t n = 0;
    for (int64_t i = 0; i < ne; i++) {
        if (map[eu[i]] < 0) map[eu[i]] = n++;
        if (map[ev[i]] < 0) map[ev[i]] = n++;
    }
    graph_t *g = xmalloc(sizeof(graph_t));
    g->n = n; g->directed = directed;
    g->orig_id = xmalloc((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i <= maxid; i++) if (map[i] >= 0) g->orig_id[map[i]] = i;

    int64_t na = directed ? ne : 2 * ne, k = 0;
    int32_t *src = xmalloc((size_t)na * sizeof(int32_t));
    int32_t *dst = xmalloc((size_t)na * sizeof(int32_t));
    for (int64_t i = 0; i < ne; i++) {
        int32_t a = map[eu[i]], b = map[ev[i]];
        if (a == b) continue;                       /* self loop */
        src[k] = a; dst[k] = b; k++;
        if (!directed) { src[k] = b; dst[k] = a; k++; }
    }
    free(eu); free(ev); free(map);

    build_csr(n, k, src, dst, &g->out_off, &g->out_adj, &g->m);
    if (directed) {
        int64_t mi;
        build_csr(n, k, dst, src, &g->in_off, &g->in_adj, &mi);
    } else {
        g->in_off = g->out_off; g->in_adj = g->out_adj;
    }
    free(src); free(dst);
    return g;
}

void graph_free(graph_t *g) {
    if (!g) return;
    if (g->directed) { free(g->in_off); free(g->in_adj); }
    free(g->out_off); free(g->out_adj); free(g->orig_id); free(g);
}
