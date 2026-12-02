/* Shared-memory KADABRA.
 *
 * P1  One shared count array. Every sampled path is added inside an omp critical
 *     section, and the stopping rule is also evaluated while holding that lock.
 *     This reproduces the design of the authors' code (natema/kadabra), so we can
 *     measure what the lock costs (weakness W2 in the proposal).
 *
 * P2  No locks. Each thread owns two "frames" (private count arrays), one for the
 *     current epoch and one for the previous one. Thread 0 ends an epoch by advancing
 *     a shared epoch number; every other thread notices between two samples, publishes
 *     its finished frame (release store) and switches to the other frame. Thread 0
 *     keeps sampling until all finished frames are published, then merges them into
 *     the global counts and evaluates the stopping rule on that consistent state.
 *     Nobody ever waits for anybody. Idea from van der Grinten, Angriman and
 *     Meyerhenke, "Parallel adaptive sampling with almost no synchronization",
 *     Euro-Par 2019; this implementation is our own.
 *
 * Both versions share the S1 building blocks (vertex-diameter bound, omega,
 * computeDelta, stopping rule) from kadabra.c.
 *
 * Correctness rule for P2: the output is exactly the merged state on which the
 * stopping rule succeeded. Samples drawn after that state (next-epoch frames) are
 * discarded, so the reported counts are the counts the rule tested.
 */
#include "kadabra.h"
#include "sampler.h"
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define CACHE_LINE 64

static void *xmalloc(size_t sz) {
    void *p = malloc(sz ? sz : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", sz); exit(1); }
    return p;
}
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}
/* zeroed, cache-line aligned, size rounded up to whole cache lines */
static void *xcalloc_aligned(size_t bytes) {
    size_t sz = (bytes + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
    void *p = aligned_alloc(CACHE_LINE, sz ? sz : CACHE_LINE);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", sz); exit(1); }
    memset(p, 0, sz ? sz : CACHE_LINE);
    return p;
}

/* ---------- common setup: diameter bound, omega, parallel pilot, computeDelta ----------
 * Each thread gets its own sampler on RNG stream (thread id + 1); S1 uses stream 0.
 * In deterministic mode the pilot's sample i uses det_stream(i) whatever thread draws it. */
typedef struct {
    int32_t     T;
    sampler_t **S;
    double     *L;          /* log(1/delta_v) */
    int64_t     every;
} setup_t;

static void common_setup(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r,
                         setup_t *st) {
    int32_t n = g->n;
    int det = p->det_samples > 0;
    double t0 = omp_get_wtime();
    memset(r, 0, sizeof(*r));

    r->vd_bound = kadabra_vd_bound(g);
    r->omega = kadabra_omega(r->vd_bound, p->lambda, p->delta);
    double t1 = omp_get_wtime(); r->t_diam = t1 - t0;

    int32_t T = omp_get_max_threads();
    st->T = T; r->threads = T;
    st->S = xmalloc((size_t)T * sizeof(sampler_t *));
    st->L = xmalloc((size_t)n * sizeof(double));
    st->every = kadabra_check_every(p, r->omega);

    r->pilot = (int64_t)(p->pilot_frac * (double)r->omega);
    if (r->pilot < 1) r->pilot = 1;
    int64_t pilot = r->pilot;

    /* pilot: private integer counts per thread, summed afterwards (sums of integers
     * in double are exact, so the result does not depend on the thread count) */
    double *bhat = xcalloc((size_t)n, sizeof(double));
    #pragma omp parallel num_threads(T)
    {
        int32_t t = omp_get_thread_num();
        sampler_t *S = sampler_new(g, p->seed, (uint64_t)t + 1);   /* first touch by owner */
        st->S[t] = S;
        uint32_t *c = xcalloc((size_t)n, sizeof(uint32_t));
        #pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < pilot; i++) {
            if (det) sampler_reseed(S, p->seed, det_stream(i));
            int32_t len = sampler_sample(S);
            for (int32_t j = 0; j < len; j++) c[S->path[j]]++;
        }
        #pragma omp critical(pilot_merge)
        for (int32_t v = 0; v < n; v++) bhat[v] += (double)c[v];
        free(c);
    }
    for (int32_t v = 0; v < n; v++) bhat[v] /= (double)pilot;
    kadabra_compute_delta(bhat, n, p->lambda, p->delta, st->L);
    free(bhat);
    r->t_pilot = omp_get_wtime() - t1;
}

static void common_finish(const graph_t *g, kadabra_result_t *r, setup_t *st) {
    for (int32_t t = 0; t < st->T; t++) {
        r->edges_visited += st->S[t]->edges_visited;
        sampler_free(st->S[t]);
    }
    free(st->S); free(st->L);
    for (int32_t v = 0; v < g->n; v++) r->bc[v] /= (double)r->tau;
    r->t_total = r->t_diam + r->t_pilot + r->t_sample + r->t_check;
}

/* ======================================================================================
 * P1: shared counts under omp critical
 * ====================================================================================== */
void kadabra_p1(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    int det = p->det_samples > 0;
    setup_t st;
    common_setup(g, p, r, &st);
    double t2 = omp_get_wtime();

    double *count = xcalloc((size_t)n, sizeof(double));
    int64_t tau = 0, every = st.every, omega = r->omega;
    _Atomic int stop = 0;
    _Atomic int64_t next = 0;                 /* deterministic mode: next sample index */
    double t_check = 0.0, t_lock_sum = 0.0;
    int64_t checks = 0, drawn = 0;

    #pragma omp parallel num_threads(st.T) reduction(+:t_lock_sum, drawn)
    {
        sampler_t *S = st.S[omp_get_thread_num()];
        while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
            if (det) {
                int64_t k = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
                if (k >= p->det_samples) break;
                sampler_reseed(S, p->seed, det_stream(r->pilot + k));
            }
            int32_t len = sampler_sample(S);
            drawn++;
            double w0 = omp_get_wtime();
            #pragma omp critical(p1_counts)
            {
                t_lock_sum += omp_get_wtime() - w0;          /* time spent waiting for the lock */
                if (!atomic_load_explicit(&stop, memory_order_relaxed)) {
                    for (int32_t j = 0; j < len; j++) count[S->path[j]] += 1.0;
                    tau++;
                    if (!det) {
                        if (tau >= omega) {
                            atomic_store_explicit(&stop, 1, memory_order_relaxed);
                        } else if (tau % every == 0) {      /* checked while holding the lock */
                            double c0 = omp_get_wtime();
                            int s = kadabra_should_stop(count, n, tau, omega, st.L, p->lambda, p->topk);
                            t_check += omp_get_wtime() - c0;
                            checks++;
                            if (s) { r->stopped_early = 1; atomic_store_explicit(&stop, 1, memory_order_relaxed); }
                        }
                    }
                }
            }
        }
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->drawn = drawn; r->checks = checks;
    r->t_check = t_check; r->t_sample = (t3 - t2) - t_check;
    r->t_lock = t_lock_sum / st.T;
    r->bc = count;
    common_finish(g, r, &st);
}

/* ======================================================================================
 * P2: private padded frames, epoch-based merge, no locks
 * ====================================================================================== */
typedef struct __attribute__((aligned(CACHE_LINE))) {
    uint32_t *cnt;          /* per-vertex hits in this frame (n entries)                  */
    int32_t  *touched;      /* vertices with cnt > 0, so merging costs O(hits), not O(n)  */
    int64_t   ntouched;
    int64_t   tau;          /* samples in this frame                                      */
} frame_t;

typedef struct __attribute__((aligned(CACHE_LINE))) {
    _Atomic int64_t v;      /* one per thread, on its own cache line                      */
} padded_i64_t;

/* Thread 0 merges frame parity par of every thread into the global counts and clears it. */
static void merge_frames(frame_t (*F)[2], int32_t T, int par, double *count, int64_t *tau) {
    for (int32_t t = 0; t < T; t++) {
        frame_t *f = &F[t][par];
        for (int64_t i = 0; i < f->ntouched; i++) {
            int32_t v = f->touched[i];
            count[v] += (double)f->cnt[v];
            f->cnt[v] = 0;
        }
        f->ntouched = 0;
        *tau += f->tau;
        f->tau = 0;
    }
}

static inline void frame_add(frame_t *f, const int32_t *path, int32_t len) {
    for (int32_t j = 0; j < len; j++) {
        int32_t v = path[j];
        if (f->cnt[v]++ == 0) f->touched[f->ntouched++] = v;
    }
    f->tau++;
}

void kadabra_p2(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    int det = p->det_samples > 0;
    setup_t st;
    common_setup(g, p, r, &st);
    int32_t T = st.T;
    double t2 = omp_get_wtime();

    frame_t (*F)[2] = xcalloc_aligned((size_t)T * sizeof(frame_t[2]));
    padded_i64_t *published = xcalloc_aligned((size_t)T * sizeof(padded_i64_t));
    _Atomic int64_t epoch = 0;   /* current epoch; frame parity = epoch & 1                */
    _Atomic int stop = 0;
    _Atomic int64_t next = 0;    /* deterministic mode: next sample index                  */

    double *count = xcalloc((size_t)n, sizeof(double));   /* global, touched by thread 0 only */
    int64_t tau = 0, checks = 0, drawn = 0, omega = r->omega;
    double t_check = 0.0, t_merge = 0.0;
    /* thread 0 ends an epoch after its own quota; the whole team then draws ~every samples */
    int64_t quota = st.every / T; if (quota < 1) quota = 1;

    #pragma omp parallel num_threads(T) reduction(+:drawn)
    {
        int32_t t = omp_get_thread_num();
        sampler_t *S = st.S[t];
        for (int par = 0; par < 2; par++) {                   /* first touch by the owner */
            F[t][par].cnt = xcalloc_aligned((size_t)n * sizeof(uint32_t));
            F[t][par].touched = xcalloc_aligned((size_t)n * sizeof(int32_t));
        }
        #pragma omp barrier
        int64_t my_e = 0;          /* epoch this thread is writing into */
        int64_t local = 0;         /* thread 0: samples in the current epoch */
        int     pending = 0;       /* thread 0: an epoch has ended but is not merged yet */
        int64_t done_e = -1;       /* thread 0: the epoch waiting to be merged */

        while (!atomic_load_explicit(&stop, memory_order_acquire)) {
            if (det) {
                int64_t k = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
                if (k >= p->det_samples) break;
                sampler_reseed(S, p->seed, det_stream(r->pilot + k));
            }
            int32_t len = sampler_sample(S);
            frame_add(&F[t][my_e & 1], S->path, len);
            drawn++;

            if (t != 0) {
                /* epoch changed? publish the finished frame and switch to the other one */
                int64_t e = atomic_load_explicit(&epoch, memory_order_acquire);
                if (e != my_e) {
                    atomic_store_explicit(&published[t].v, my_e + 1, memory_order_release);
                    my_e = e;
                }
                continue;
            }

            /* ---- thread 0 ---- */
            if (!pending && ++local >= quota) {
                done_e = my_e;
                my_e = done_e + 1;
                atomic_store_explicit(&published[0].v, done_e + 1, memory_order_relaxed);
                atomic_store_explicit(&epoch, my_e, memory_order_release);   /* others switch */
                pending = 1; local = 0;
            }
            if (pending) {
                /* merge only once every thread has published; until then keep sampling */
                int ready = 1;
                for (int32_t u = 1; u < T && ready; u++)
                    if (atomic_load_explicit(&published[u].v, memory_order_acquire) < done_e + 1) ready = 0;
                if (ready) {
                    double m0 = omp_get_wtime();
                    merge_frames(F, T, (int)(done_e & 1), count, &tau);
                    double m1 = omp_get_wtime();
                    t_merge += m1 - m0;
                    pending = 0;
                    if (!det) {
                        int s = kadabra_should_stop(count, n, tau, omega, st.L, p->lambda, p->topk);
                        checks++;
                        if (s) {
                            if (tau < omega) r->stopped_early = 1;
                            atomic_store_explicit(&stop, 1, memory_order_release);
                        }
                    }
                    t_check += omp_get_wtime() - m1;
                }
            }
        }
        /* leaving: never wait for a thread that has stopped sampling */
        atomic_store_explicit(&published[t].v, INT64_MAX, memory_order_release);
    }
    /* deterministic mode: every drawn sample counts, so sweep up the unmerged frames.
     * adaptive mode: unmerged frames hold samples drawn after the validated state; drop them. */
    if (det) {
        merge_frames(F, T, 0, count, &tau);
        merge_frames(F, T, 1, count, &tau);
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->drawn = drawn; r->checks = checks;
    r->t_merge = t_merge;
    r->t_check = t_merge + t_check;            /* time thread 0 spent away from sampling */
    r->t_sample = (t3 - t2) - r->t_check;
    r->bc = count;

    for (int32_t t = 0; t < T; t++)
        for (int par = 0; par < 2; par++) { free(F[t][par].cnt); free(F[t][par].touched); }
    free(F); free(published);
    common_finish(g, r, &st);
}
