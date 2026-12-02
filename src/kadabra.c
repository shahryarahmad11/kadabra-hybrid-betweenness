/* KADABRA (Borassi & Natale, ESA 2016): adaptive sampling for betweenness.
 * Absolute-error mode: every |b~(v) - b(v)| <= lambda with probability >= 1 - delta.
 * Top-k mode: stop once the k largest are separated from the rest (or within lambda). */
#include "kadabra.h"
#include "sampler.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define BALANCE 0.001   /* share of delta spread evenly over all vertices (as in the original code) */

void kadabra_default_params(kadabra_params_t *p) {
    p->lambda = 0.01; p->delta = 0.1; p->topk = 0; p->seed = 42;
    p->check_every = 0; p->pilot_frac = 0.01; p->fixed_samples = 0; p->threads = 0;
}

int64_t kadabra_check_every(const kadabra_params_t *p, int64_t omega) {
    int64_t every = p->check_every;
    if (every <= 0) { every = omega / 500; if (every < 256) every = 256; if (every > 10000) every = 10000; }
    return every;
}

/* ---------- vertex-diameter upper bound ------------------------------------------------
 * Undirected: for each connected component, one BFS from a root gives ecc(root);
 *             every shortest path has at most 2*ecc(root) edges, i.e. 2*ecc+1 vertices.
 * Directed:   a shortest path has at most |weak component| vertices (conservative). */
int64_t kadabra_vd_bound(const graph_t *g) {
    int32_t n = g->n;
    int32_t *dist = malloc((size_t)n * sizeof(int32_t));
    int32_t *q    = malloc((size_t)n * sizeof(int32_t));
    for (int32_t v = 0; v < n; v++) dist[v] = -1;
    int32_t hub = 0;
    for (int32_t v = 1; v < n; v++) if (out_deg(g, v) + in_deg(g, v) > out_deg(g, hub) + in_deg(g, hub)) hub = v;
    int64_t best = 1;
    for (int32_t pass = -1; pass < n; pass++) {
        int32_t r = (pass < 0) ? hub : pass;
        if (dist[r] >= 0) continue;
        int64_t head = 0, tail = 0; int32_t ecc = 0;
        dist[r] = 0; q[tail++] = r;
        while (head < tail) {               /* BFS on the underlying undirected graph */
            int32_t u = q[head++];
            if (dist[u] > ecc) ecc = dist[u];
            for (int side = 0; side < (g->directed ? 2 : 1); side++) {
                const int64_t *off = side ? g->in_off : g->out_off;
                const int32_t *adj = side ? g->in_adj : g->out_adj;
                for (int64_t e = off[u]; e < off[u + 1]; e++) {
                    int32_t w = adj[e];
                    if (dist[w] < 0) { dist[w] = dist[u] + 1; q[tail++] = w; }
                }
            }
        }
        int64_t b = g->directed ? tail : 2 * (int64_t)ecc + 1;
        if (b > best) best = b;
    }
    free(dist); free(q);
    return best;
}

/* omega = c/lambda^2 * (floor(log2(VD-2)) + 1 + ln(2/delta)), c = 0.5 (Riondato-Kornaropoulos) */
int64_t kadabra_omega(int64_t vd, double lambda, double delta) {
    double lg = (vd > 3) ? floor(log2((double)(vd - 2))) : 0.0;
    return (int64_t)ceil(0.5 / (lambda * lambda) * (lg + 1.0 + log(2.0 / delta)));
}

/* ---------- per-vertex failure budgets (computeDelta) -----------------------------------
 * delta_L(v) = delta_U(v) = exp(-C lambda^2 / bhat(v)) + delta*BALANCE/(4n),
 * with C chosen by bisection so that sum_v (delta_L + delta_U) <= delta/2. */
void kadabra_compute_delta(const double *bhat, int32_t n, double lambda, double delta,
                           double *log_inv_delta) {
    double target = delta / 2.0 * (1.0 - BALANCE);
    double lo = 0.0, hi = log(2.0 * n / target) / (lambda * lambda) + 1.0;
    for (int it = 0; it < 100; it++) {
        double c = 0.5 * (lo + hi), sum = 0.0;
        for (int32_t v = 0; v < n; v++)
            if (bhat[v] > 0) sum += 2.0 * exp(-c * lambda * lambda / bhat[v]);
        if (sum > target) lo = c; else hi = c;
    }
    double floor_d = delta * BALANCE / (4.0 * n);
    for (int32_t v = 0; v < n; v++) {
        double d = floor_d + (bhat[v] > 0 ? exp(-hi * lambda * lambda / bhat[v]) : 0.0);
        log_inv_delta[v] = -log(d);
    }
}

/* ---------- error bounds (as in Algorithm 1 / the authors' code) ----------------------- */
double kadabra_f(double bt, double L, double omega, double tau) {
    double tmp = omega / tau - 1.0 / 3.0;
    double err = L / tau * (-tmp + sqrt(tmp * tmp + 2.0 * bt * omega / L));
    return err < bt ? err : bt;
}
double kadabra_g(double bt, double L, double omega, double tau) {
    double tmp = omega / tau + 1.0 / 3.0;
    double err = L / tau * (tmp + sqrt(tmp * tmp + 2.0 * bt * omega / L));
    return err < 1.0 - bt ? err : 1.0 - bt;
}

/* ---------- stopping rule ---------------------------------------------------------------- */
static int abs_ok(const double *count, int32_t n, double tau, double om,
                  const double *L, double lambda) {
    for (int32_t v = 0; v < n; v++) {
        double bt = count[v] / tau;
        if (kadabra_g(bt, L[v], om, tau) > lambda) return 0;
        if (kadabra_f(bt, L[v], om, tau) > lambda) return 0;
    }
    return 1;
}

static void heap_down(int32_t *h, int32_t k, int32_t i, const double *key) {
    for (;;) {
        int32_t l = 2 * i + 1, r = l + 1, s = i;
        if (l < k && key[h[l]] < key[h[s]]) s = l;
        if (r < k && key[h[r]] < key[h[s]]) s = r;
        if (s == i) return;
        int32_t t = h[i]; h[i] = h[s]; h[s] = t; i = s;
    }
}

static int topk_ok(const double *count, int32_t n, double tau, double om,
                   const double *L, double lambda, int32_t k) {
    if (k >= n) return abs_ok(count, n, tau, om, L, lambda);
    /* min-heap of the k largest counts */
    int32_t *h = malloc((size_t)k * sizeof(int32_t));
    char *in_top = calloc((size_t)n, 1);
    for (int32_t i = 0; i < k; i++) h[i] = i;
    for (int32_t i = k / 2 - 1; i >= 0; i--) heap_down(h, k, i, count);
    for (int32_t v = k; v < n; v++)
        if (count[v] > count[h[0]]) { h[0] = v; heap_down(h, k, 0, count); }
    for (int32_t i = 0; i < k; i++) in_top[h[i]] = 1;
    /* largest upper bound outside the top k */
    double maxU_rest = 0.0; int32_t arg_rest = -1;
    for (int32_t v = 0; v < n; v++) {
        if (in_top[v]) continue;
        double bt = count[v] / tau, U = bt + kadabra_g(bt, L[v], om, tau);
        if (U > maxU_rest) { maxU_rest = U; arg_rest = v; }
    }
    /* sort top k by estimate, descending (k is small: insertion sort) */
    for (int32_t i = 1; i < k; i++) {
        int32_t x = h[i], j = i - 1;
        while (j >= 0 && count[h[j]] < count[x]) { h[j + 1] = h[j]; j--; }
        h[j + 1] = x;
    }
    int ok = 1;
    for (int32_t i = 0; i < k && ok; i++) {
        int32_t v = h[i];
        double bv = count[v] / tau;
        double Lv = bv - kadabra_f(bv, L[v], om, tau), Uv = bv + kadabra_g(bv, L[v], om, tau);
        double Unext; int32_t w;
        if (i + 1 < k) { w = h[i + 1]; double bw = count[w] / tau; Unext = bw + kadabra_g(bw, L[w], om, tau); }
        else           { w = arg_rest; Unext = maxU_rest; }
        int separated = Lv > Unext;
        int tight = (Uv - bv <= lambda) && (bv - Lv <= lambda);
        if (w >= 0) {
            double bw = count[w] / tau;
            tight = tight && kadabra_g(bw, L[w], om, tau) <= lambda && kadabra_f(bw, L[w], om, tau) <= lambda;
        }
        ok = separated || tight;
    }
    free(h); free(in_top);
    return ok;
}

int kadabra_should_stop(const double *count, int32_t n, int64_t tau, int64_t omega,
                        const double *L, double lambda, int32_t topk) {
    if (tau >= omega) return 1;
    if (tau == 0) return 0;
    double t = (double)tau, om = (double)omega;
    if (topk > 0) return topk_ok(count, n, t, om, L, lambda, topk);
    return abs_ok(count, n, t, om, L, lambda);
}

/* ---------- sequential driver (S1) ----------------------------------------------------- */
void kadabra_seq(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    double t0 = omp_get_wtime();
    memset(r, 0, sizeof(*r));

    r->vd_bound = kadabra_vd_bound(g);
    r->omega = kadabra_omega(r->vd_bound, p->lambda, p->delta);
    double t1 = omp_get_wtime(); r->t_diam = t1 - t0;

    sampler_t *S = sampler_new(g, p->seed, 0);
    double *count = calloc((size_t)n, sizeof(double));
    double *L = malloc((size_t)n * sizeof(double));

    if (p->fixed_samples > 0) {            /* deterministic mode: fixed sample set */
        double t2 = omp_get_wtime();
        for (int64_t i = 0; i < p->fixed_samples; i++) {
            sampler_reseed(S, p->seed, (uint64_t)i);
            int32_t len = sampler_sample(S);
            for (int32_t j = 0; j < len; j++) count[S->path[j]] += 1.0;
        }
        double t3 = omp_get_wtime();
        r->tau = p->fixed_samples; r->t_sample = t3 - t2; r->t_total = t3 - t0;
        r->edges_visited = S->edges_visited; r->bc = count;
        for (int32_t v = 0; v < n; v++) r->bc[v] /= (double)r->tau;
        sampler_free(S); free(L);
        return;
    }

    /* pilot run: rough estimates to split the failure budget */
    r->pilot = (int64_t)(p->pilot_frac * (double)r->omega);
    if (r->pilot < 1) r->pilot = 1;
    for (int64_t i = 0; i < r->pilot; i++) {
        int32_t len = sampler_sample(S);
        for (int32_t j = 0; j < len; j++) count[S->path[j]] += 1.0;
    }
    for (int32_t v = 0; v < n; v++) count[v] /= (double)r->pilot;
    kadabra_compute_delta(count, n, p->lambda, p->delta, L);
    memset(count, 0, (size_t)n * sizeof(double));   /* fresh, independent samples from here */
    double t2 = omp_get_wtime(); r->t_pilot = t2 - t1;

    int64_t every = kadabra_check_every(p, r->omega);

    int64_t tau = 0;
    double t_check = 0.0;
    for (;;) {
        int32_t len = sampler_sample(S);
        for (int32_t j = 0; j < len; j++) count[S->path[j]] += 1.0;
        tau++;
        if (tau >= r->omega) break;
        if (tau % every == 0) {
            double c0 = omp_get_wtime();
            int stop = kadabra_should_stop(count, n, tau, r->omega, L, p->lambda, p->topk);
            t_check += omp_get_wtime() - c0;
            if (stop) { r->stopped_early = 1; break; }
        }
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->t_check = t_check; r->t_sample = (t3 - t2) - t_check;
    r->edges_visited = S->edges_visited;
    r->bc = count;
    for (int32_t v = 0; v < n; v++) r->bc[v] /= (double)tau;
    r->t_total = t3 - t0;
    sampler_free(S); free(L);
}
