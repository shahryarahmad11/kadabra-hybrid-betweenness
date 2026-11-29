#include "sampler.h"
#include <stdlib.h>
#include <stdio.h>

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}

sampler_t *sampler_new(const graph_t *g, uint64_t seed, uint64_t stream) {
    sampler_t *S = xcalloc(1, sizeof(sampler_t));
    int32_t n = g->n;
    S->g = g;
    S->dist_s = xcalloc(n, sizeof(int32_t)); S->dist_t = xcalloc(n, sizeof(int32_t));
    for (int32_t v = 0; v < n; v++) S->dist_s[v] = S->dist_t[v] = -1;
    S->sig_s = xcalloc(n, sizeof(double));   S->sig_t = xcalloc(n, sizeof(double));
    S->touched = xcalloc(n, sizeof(int32_t));
    S->fs = xcalloc(n, sizeof(int32_t)); S->ft = xcalloc(n, sizeof(int32_t));
    S->nxt = xcalloc(n, sizeof(int32_t));
    S->path = xcalloc(n, sizeof(int32_t));
    S->cut_cap = 1024;
    S->cut_u = xcalloc(S->cut_cap, sizeof(int32_t)); S->cut_w = xcalloc(S->cut_cap, sizeof(int32_t));
    S->cut_wt = xcalloc(S->cut_cap, sizeof(double));
    rng_seed(&S->rng, seed, stream);
    return S;
}

void sampler_free(sampler_t *S) {
    if (!S) return;
    free(S->dist_s); free(S->dist_t); free(S->sig_s); free(S->sig_t); free(S->touched);
    free(S->fs); free(S->ft); free(S->nxt); free(S->path);
    free(S->cut_u); free(S->cut_w); free(S->cut_wt); free(S);
}

static inline void add_cut(sampler_t *S, int32_t u, int32_t w, double wt) {
    if (S->ncut == S->cut_cap) {
        S->cut_cap *= 2;
        S->cut_u  = realloc(S->cut_u,  (size_t)S->cut_cap * sizeof(int32_t));
        S->cut_w  = realloc(S->cut_w,  (size_t)S->cut_cap * sizeof(int32_t));
        S->cut_wt = realloc(S->cut_wt, (size_t)S->cut_cap * sizeof(double));
        if (!S->cut_u || !S->cut_w || !S->cut_wt) { fprintf(stderr, "out of memory\n"); exit(1); }
    }
    S->cut_u[S->ncut] = u; S->cut_w[S->ncut] = w; S->cut_wt[S->ncut] = wt; S->ncut++;
}

static void reset(sampler_t *S) {
    for (int64_t i = 0; i < S->ntouched; i++) {
        int32_t v = S->touched[i];
        S->dist_s[v] = S->dist_t[v] = -1;
        S->sig_s[v] = S->sig_t[v] = 0.0;
    }
    S->ntouched = 0;
    S->ncut = 0;
}

int32_t sampler_sample_pair(sampler_t *S, int32_t s, int32_t t) {
    const graph_t *g = S->g;
    S->path_len = 0;
    S->dist_s[s] = 0; S->sig_s[s] = 1.0; S->touched[S->ntouched++] = s;
    S->dist_t[t] = 0; S->sig_t[t] = 1.0; S->touched[S->ntouched++] = t;
    int64_t nfs = 1, nft = 1;
    S->fs[0] = s; S->ft[0] = t;
    int32_t ks = 0, kt = 0;
    int64_t cost_s = out_deg(g, s), cost_t = in_deg(g, t);
    int found = 0;

    while (!found) {
        if (nfs == 0 || nft == 0) { reset(S); return 0; }   /* t not reachable from s */
        int64_t nn = 0, cost_next = 0;
        if (cost_s <= cost_t) {
            /* expand the s side by one level along out-arcs */
            for (int64_t i = 0; i < nfs; i++) {
                int32_t u = S->fs[i];
                for (int64_t e = g->out_off[u]; e < g->out_off[u + 1]; e++) {
                    int32_t w = g->out_adj[e];
                    if (S->dist_t[w] >= 0) {               /* meets the t side: dist_t[w] == kt */
                        add_cut(S, u, w, S->sig_s[u] * S->sig_t[w]);
                        found = 1;
                    } else if (S->dist_s[w] < 0) {
                        S->dist_s[w] = ks + 1; S->sig_s[w] = S->sig_s[u];
                        S->touched[S->ntouched++] = w;
                        S->nxt[nn++] = w; cost_next += out_deg(g, w);
                    } else if (S->dist_s[w] == ks + 1) {
                        S->sig_s[w] += S->sig_s[u];
                    }
                }
                S->edges_visited += (uint64_t)out_deg(g, u);
            }
            if (!found) {
                int32_t *tmp = S->fs; S->fs = S->nxt; S->nxt = tmp;
                nfs = nn; cost_s = cost_next; ks++;
            }
        } else {
            /* expand the t side by one level along in-arcs */
            for (int64_t i = 0; i < nft; i++) {
                int32_t w = S->ft[i];
                for (int64_t e = g->in_off[w]; e < g->in_off[w + 1]; e++) {
                    int32_t u = g->in_adj[e];
                    if (S->dist_s[u] >= 0) {               /* meets the s side: dist_s[u] == ks */
                        add_cut(S, u, w, S->sig_s[u] * S->sig_t[w]);
                        found = 1;
                    } else if (S->dist_t[u] < 0) {
                        S->dist_t[u] = kt + 1; S->sig_t[u] = S->sig_t[w];
                        S->touched[S->ntouched++] = u;
                        S->nxt[nn++] = u; cost_next += in_deg(g, u);
                    } else if (S->dist_t[u] == kt + 1) {
                        S->sig_t[u] += S->sig_t[w];
                    }
                }
                S->edges_visited += (uint64_t)in_deg(g, w);
            }
            if (!found) {
                int32_t *tmp = S->ft; S->ft = S->nxt; S->nxt = tmp;
                nft = nn; cost_t = cost_next; kt++;
            }
        }
    }

    /* pick a cut arc u->w with probability sig_s[u]*sig_t[w] / sigma_st */
    double total = 0.0;
    for (int64_t i = 0; i < S->ncut; i++) total += S->cut_wt[i];
    double r = rng_unit(&S->rng) * total, acc = 0.0;
    int64_t pick = S->ncut - 1;
    for (int64_t i = 0; i < S->ncut; i++) { acc += S->cut_wt[i]; if (r < acc) { pick = i; break; } }
    int32_t u = S->cut_u[pick], w = S->cut_w[pick];

    /* walk u -> s: choose predecessor p with probability sig_s[p] / sig_s[cur] */
    int32_t cur = u;
    while (cur != s) {
        S->path[S->path_len++] = cur;
        double rr = rng_unit(&S->rng) * S->sig_s[cur], a = 0.0;
        int32_t nextv = -1;
        for (int64_t e = g->in_off[cur]; e < g->in_off[cur + 1]; e++) {
            int32_t p = g->in_adj[e];
            if (S->dist_s[p] == S->dist_s[cur] - 1 && S->dist_s[p] >= 0) {
                a += S->sig_s[p]; nextv = p;
                if (rr < a) break;
            }
        }
        cur = nextv;
    }
    /* walk w -> t: choose successor q with probability sig_t[q] / sig_t[cur] */
    cur = w;
    while (cur != t) {
        S->path[S->path_len++] = cur;
        double rr = rng_unit(&S->rng) * S->sig_t[cur], a = 0.0;
        int32_t nextv = -1;
        for (int64_t e = g->out_off[cur]; e < g->out_off[cur + 1]; e++) {
            int32_t q = g->out_adj[e];
            if (S->dist_t[q] == S->dist_t[cur] - 1 && S->dist_t[q] >= 0) {
                a += S->sig_t[q]; nextv = q;
                if (rr < a) break;
            }
        }
        cur = nextv;
    }
    reset(S);
    return S->path_len;
}

int32_t sampler_sample(sampler_t *S) {
    int32_t n = S->g->n;
    int32_t s = (int32_t)rng_below(&S->rng, (uint64_t)n);
    int32_t t = (int32_t)rng_below(&S->rng, (uint64_t)(n - 1));
    if (t >= s) t++;
    return sampler_sample_pair(S, s, t);
}
