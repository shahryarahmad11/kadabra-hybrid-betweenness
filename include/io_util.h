#ifndef IO_UTIL_H
#define IO_UTIL_H
#include "graph.h"
#include <stdio.h>
#include <stdlib.h>
typedef struct { int64_t id; int32_t v; } pr;
static inline int pr_cmp(const void *x, const void *y) {
    int64_t p = ((const pr *)x)->id, q = ((const pr *)y)->id; return (p > q) - (p < q);
}
/* Writes "original_id score" per line, in original-id order. */
static inline int write_scores(const char *path, const graph_t *g, const double *bc) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return -1; }
    int32_t n = g->n;
    /* internal ids follow first appearance in the file; sort by original id for easy diffs */
    pr *a = malloc((size_t)n * sizeof(pr));
    for (int32_t i = 0; i < n; i++) { a[i].id = g->orig_id[i]; a[i].v = i; }
    qsort(a, (size_t)n, sizeof(pr), pr_cmp);
    for (int32_t i = 0; i < n; i++) fprintf(f, "%lld %.10e\n", (long long)a[i].id, bc[a[i].v]);
    free(a); fclose(f);
    return 0;
}
#endif
