/* OpenMP versions of KADABRA (shared memory, one machine).
 *
 * P1  "as in the original code": every thread samples on its own, but each finished
 *     sample is added to ONE shared count array inside an omp critical section, and the
 *     stopping check also runs inside that lock. Threads queue on the lock.
 *
 * P2  our version (C1): every thread counts into its own private frame (padded to
 *     64-byte cache lines, so threads never write the same line). Work is cut into
 *     epochs; inside an epoch threads grab samples from a shared atomic counter
 *     (dynamic balance, important for the M2's performance + efficiency cores).
 *     At the end of an epoch the frames are merged in parallel (each thread sums a
 *     slice of vertices) and the stop rule is evaluated in parallel. No locks.
 *
 * Both share the pilot / budget / stopping-rule code with the sequential S1. */
#include "kadabra.h"
#include "sampler.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <stdatomic.h>

#define CACHE_LINE 64

static int nthreads_of(const kadabra_params_t *p) {
    return p->threads > 0 ? p->threads : omp_get_max_threads();
}

/* one private frame per thread, each on its own cache lines */
static uint32_t **alloc_frames(int T, int32_t n) {
    size_t bytes = ((size_t)n * sizeof(uint32_t) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
    uint32_t **f = malloc((size_t)T * sizeof(uint32_t *));
    for (int t = 0; t < T; t++) {
        f[t] = aligned_alloc(CACHE_LINE, bytes);
        if (!f[t]) { fprintf(stderr, "out of memory\n"); exit(1); }
        memset(f[t], 0, bytes);
    }
    return f;
}
static void free_frames(uint32_t **f, int T) { for (int t = 0; t < T; t++) free(f[t]); free(f); }

/* ============================ P2: private frames + asynchronous epochs ============================
 * Design of van der Grinten, Angriman and Meyerhenke (Euro-Par 2019), first implemented for this
 * project by F. Jahangir; merged here into the common code base.
 *   - each thread owns TWO private frames (padded, cache-line aligned), one for the current epoch
 *     and one for the previous one, plus a list of the vertices it touched (merge costs O(hits),
 *     not O(n));
 *   - thread 0 ends an epoch by advancing a shared epoch number; every other thread notices it
 *     between two samples, publishes its finished frame (release store) and switches frames;
 *   - thread 0 keeps sampling until all finished frames are published, then merges them and runs
 *     the stopping rule on that consistent state. Nobody waits at a barrier.
 *   - the output is exactly the merged state on which the rule succeeded; samples drawn after it
 *     are discarded.                                                                               */
typedef struct __attribute__((aligned(CACHE_LINE))) {
    uint32_t *cnt;          /* per-vertex hits in this frame (n entries)  */
    int32_t  *touched;      /* vertices with cnt > 0                      */
    int64_t   ntouched;
    int64_t   tau;          /* samples in this frame                      */
} frame_t;
typedef struct __attribute__((aligned(CACHE_LINE))) { _Atomic int64_t v; } padded_atomic_t;

static void merge_frame_set(frame_t (*F)[2], int T, int par, double *count, int64_t *tau) {
    for (int t = 0; t < T; t++) {
        frame_t *f = &F[t][par];
        for (int64_t i = 0; i < f->ntouched; i++) {
            int32_t v = f->touched[i];
            count[v] += (double)f->cnt[v];
            f->cnt[v] = 0;
        }
        f->ntouched = 0;
        *tau += f->tau; f->tau = 0;
    }
}
static inline void frame_add(frame_t *f, const int32_t *path, int32_t len) {
    for (int32_t j = 0; j < len; j++) {
        int32_t v = path[j];
        if (f->cnt[v]++ == 0) f->touched[f->ntouched++] = v;
    }
    f->tau++;
}

void kadabra_omp_p2(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    int T = nthreads_of(p);
    double t0 = omp_get_wtime();
    memset(r, 0, sizeof(*r));
    double *count = calloc((size_t)n, sizeof(double));
    double *L = malloc((size_t)n * sizeof(double));
    sampler_t **S = malloc((size_t)T * sizeof(sampler_t *));
    for (int t = 0; t < T; t++) S[t] = sampler_new(g, p->seed, (uint64_t)t + 1);

    if (p->fixed_samples > 0) {
        /* deterministic mode: sample i is seeded from (seed, i) -> identical counts to S1 */
        uint32_t **frame = alloc_frames(T, n);
        double t2 = omp_get_wtime();
        int64_t N = p->fixed_samples;
        #pragma omp parallel num_threads(T)
        {
            int t = omp_get_thread_num();
            sampler_t *s = S[t]; uint32_t *fr = frame[t];
            #pragma omp for schedule(dynamic, 64)
            for (int64_t i = 0; i < N; i++) {
                sampler_reseed(s, p->seed, (uint64_t)i);
                int32_t len = sampler_sample(s);
                for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
            }
            #pragma omp for schedule(static)
            for (int32_t v = 0; v < n; v++) {
                uint64_t sum = 0;
                for (int k = 0; k < T; k++) sum += frame[k][v];
                count[v] = (double)sum;
            }
        }
        double t3 = omp_get_wtime();
        r->tau = N; r->t_sample = t3 - t2; r->t_total = t3 - t0;
        for (int t = 0; t < T; t++) r->edges_visited += S[t]->edges_visited;
        for (int32_t v = 0; v < n; v++) count[v] /= (double)N;
        r->bc = count;
        for (int t = 0; t < T; t++) sampler_free(S[t]);
        free(S); free_frames(frame, T); free(L);
        return;
    }

    r->vd_bound = kadabra_vd_bound(g);
    r->omega = kadabra_omega(r->vd_bound, p->lambda, p->delta);
    double t1 = omp_get_wtime(); r->t_diam = t1 - t0;
    r->pilot = (int64_t)(p->pilot_frac * (double)r->omega);
    if (r->pilot < 1) r->pilot = 1;
    int64_t pilot = r->pilot, omega = r->omega;

    /* parallel pilot with private integer counts (exact sums -> independent of T) */
    #pragma omp parallel num_threads(T)
    {
        sampler_t *s = S[omp_get_thread_num()];
        uint32_t *c = calloc((size_t)n, sizeof(uint32_t));
        #pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < pilot; i++) {
            int32_t len = sampler_sample(s);
            for (int32_t j = 0; j < len; j++) c[s->path[j]]++;
        }
        #pragma omp critical(p2_pilot)
        for (int32_t v = 0; v < n; v++) count[v] += (double)c[v];
        free(c);
    }
    for (int32_t v = 0; v < n; v++) count[v] /= (double)pilot;
    kadabra_compute_delta(count, n, p->lambda, p->delta, L);
    memset(count, 0, (size_t)n * sizeof(double));
    double t2 = omp_get_wtime(); r->t_pilot = t2 - t1;

    frame_t (*F)[2] = aligned_alloc(CACHE_LINE, ((size_t)T * sizeof(frame_t[2]) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE);
    memset(F, 0, (size_t)T * sizeof(frame_t[2]));
    padded_atomic_t *published = aligned_alloc(CACHE_LINE, ((size_t)T * sizeof(padded_atomic_t) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE);
    for (int t = 0; t < T; t++) atomic_init(&published[t].v, 0);
    _Atomic int64_t epoch = 0;
    _Atomic int stop = 0;
    int64_t tau = 0;
    double t_check = 0.0;
    int64_t quota = kadabra_check_every(p, omega) / T; if (quota < 1) quota = 1;

    #pragma omp parallel num_threads(T)
    {
        int t = omp_get_thread_num();
        sampler_t *s = S[t];
        for (int par = 0; par < 2; par++) {               /* first touch by the owner */
            size_t cb = ((size_t)n * sizeof(uint32_t) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
            size_t tb = ((size_t)n * sizeof(int32_t) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
            F[t][par].cnt = aligned_alloc(CACHE_LINE, cb); memset(F[t][par].cnt, 0, cb);
            F[t][par].touched = aligned_alloc(CACHE_LINE, tb);
            F[t][par].ntouched = 0; F[t][par].tau = 0;
        }
        #pragma omp barrier
        int64_t my_e = 0, local = 0, done_e = -1;
        int pending = 0;
        while (!atomic_load_explicit(&stop, memory_order_acquire)) {
            int32_t len = sampler_sample(s);
            frame_add(&F[t][my_e & 1], s->path, len);
            if (t != 0) {
                int64_t e = atomic_load_explicit(&epoch, memory_order_acquire);
                if (e != my_e) {                          /* publish finished frame, switch */
                    atomic_store_explicit(&published[t].v, my_e + 1, memory_order_release);
                    my_e = e;
                }
                continue;
            }
            /* ---- thread 0: ends epochs, merges, checks ---- */
            if (!pending && ++local >= quota) {
                done_e = my_e; my_e = done_e + 1;
                atomic_store_explicit(&published[0].v, done_e + 1, memory_order_relaxed);
                atomic_store_explicit(&epoch, my_e, memory_order_release);
                pending = 1; local = 0;
            }
            if (pending) {
                int ready = 1;
                for (int u = 1; u < T && ready; u++)
                    if (atomic_load_explicit(&published[u].v, memory_order_acquire) < done_e + 1) ready = 0;
                if (ready) {
                    double c0 = omp_get_wtime();
                    merge_frame_set(F, T, (int)(done_e & 1), count, &tau);
                    pending = 0;
                    int st = kadabra_should_stop(count, n, tau, omega, L, p->lambda, p->topk);
                    if (st) {
                        if (tau < omega) r->stopped_early = 1;
                        atomic_store_explicit(&stop, 1, memory_order_release);
                    }
                    t_check += omp_get_wtime() - c0;
                }
            }
        }
        atomic_store_explicit(&published[t].v, INT64_MAX, memory_order_release);
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->t_check = t_check; r->t_sample = (t3 - t2) - t_check; r->t_total = t3 - t0;
    for (int t = 0; t < T; t++) r->edges_visited += S[t]->edges_visited;
    for (int32_t v = 0; v < n; v++) count[v] /= (double)tau;
    r->bc = count;
    for (int t = 0; t < T; t++) {
        for (int par = 0; par < 2; par++) { free(F[t][par].cnt); free(F[t][par].touched); }
        sampler_free(S[t]);
    }
    free(F); free(published); free(S); free(L);
}

/* ============================ P1: one shared array + lock ============================ */
void kadabra_omp_p1(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    int T = nthreads_of(p);
    double t0 = omp_get_wtime();
    memset(r, 0, sizeof(*r));
    double *count = calloc((size_t)n, sizeof(double));
    double *L = malloc((size_t)n * sizeof(double));
    sampler_t **S = malloc((size_t)T * sizeof(sampler_t *));
    for (int t = 0; t < T; t++) S[t] = sampler_new(g, p->seed, (uint64_t)t + 1);

    if (p->fixed_samples > 0) {
        double t2 = omp_get_wtime();
        int64_t N = p->fixed_samples;
        #pragma omp parallel for num_threads(T) schedule(dynamic, 64)
        for (int64_t i = 0; i < N; i++) {
            sampler_t *s = S[omp_get_thread_num()];
            sampler_reseed(s, p->seed, (uint64_t)i);
            int32_t len = sampler_sample(s);
            #pragma omp critical(kadabra_counts)
            for (int32_t j = 0; j < len; j++) count[s->path[j]] += 1.0;
        }
        double t3 = omp_get_wtime();
        r->tau = N; r->t_sample = t3 - t2; r->t_total = t3 - t0;
        for (int t = 0; t < T; t++) r->edges_visited += S[t]->edges_visited;
        for (int32_t v = 0; v < n; v++) count[v] /= (double)N;
        r->bc = count;
        for (int t = 0; t < T; t++) sampler_free(S[t]);
        free(S); free(L);
        return;
    }

    r->vd_bound = kadabra_vd_bound(g);
    r->omega = kadabra_omega(r->vd_bound, p->lambda, p->delta);
    double t1 = omp_get_wtime(); r->t_diam = t1 - t0;
    r->pilot = (int64_t)(p->pilot_frac * (double)r->omega);
    if (r->pilot < 1) r->pilot = 1;
    int64_t every = kadabra_check_every(p, r->omega);

    /* pilot: same locking pattern */
    int64_t pilot_taken = 0;
    #pragma omp parallel num_threads(T)
    {
        sampler_t *s = S[omp_get_thread_num()];
        for (;;) {
            int64_t my;
            #pragma omp atomic capture
            my = pilot_taken++;
            if (my >= r->pilot) break;
            int32_t len = sampler_sample(s);
            #pragma omp critical(kadabra_counts)
            for (int32_t j = 0; j < len; j++) count[s->path[j]] += 1.0;
        }
    }
    for (int32_t v = 0; v < n; v++) count[v] /= (double)r->pilot;
    kadabra_compute_delta(count, n, p->lambda, p->delta, L);
    memset(count, 0, (size_t)n * sizeof(double));
    double t2 = omp_get_wtime(); r->t_pilot = t2 - t1;

    int64_t tau = 0; int stop = 0; double t_check = 0;
    #pragma omp parallel num_threads(T)
    {
        sampler_t *s = S[omp_get_thread_num()];
        for (;;) {
            int st;
            #pragma omp atomic read
            st = stop;
            if (st) break;
            int32_t len = sampler_sample(s);
            #pragma omp critical(kadabra_counts)
            {
                if (!stop) {
                    for (int32_t j = 0; j < len; j++) count[s->path[j]] += 1.0;
                    tau++;
                    if (tau >= r->omega) stop = 1;
                    else if (tau % every == 0) {
                        double c0 = omp_get_wtime();
                        if (kadabra_should_stop(count, n, tau, r->omega, L, p->lambda, p->topk)) {
                            stop = 1; r->stopped_early = 1;
                        }
                        t_check += omp_get_wtime() - c0;
                    }
                }
            }
        }
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->t_check = t_check; r->t_sample = (t3 - t2) - t_check; r->t_total = t3 - t0;
    for (int t = 0; t < T; t++) r->edges_visited += S[t]->edges_visited;
    for (int32_t v = 0; v < n; v++) count[v] /= (double)tau;
    r->bc = count;
    for (int t = 0; t < T; t++) sampler_free(S[t]);
    free(S); free(L);
}
