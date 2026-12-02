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

/* parallel absolute-error check; called by all threads of a parallel region.
 * *fail is a shared flag that the caller reset to 0 before the call. */
static int abs_fail_parallel(const double *count, int32_t n, double tau, double om,
                             const double *L, double lambda, int *fail) {
    int local = 0;
    #pragma omp for schedule(static) nowait
    for (int32_t v = 0; v < n; v++) {
        if (local) continue;
        double bt = count[v] / tau;
        if (kadabra_g(bt, L[v], om, tau) > lambda || kadabra_f(bt, L[v], om, tau) > lambda) local = 1;
    }
    if (local) {
        #pragma omp atomic write
        *fail = 1;
    }
    #pragma omp barrier
    int f;
    #pragma omp atomic read
    f = *fail;
    return f;
}

/* ============================ P2: private frames + epochs ============================ */
void kadabra_omp_p2(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r) {
    int32_t n = g->n;
    int T = nthreads_of(p);
    double t0 = omp_get_wtime();
    memset(r, 0, sizeof(*r));
    double *count = calloc((size_t)n, sizeof(double));
    double *L = malloc((size_t)n * sizeof(double));
    uint32_t **frame = alloc_frames(T, n);
    sampler_t **S = malloc((size_t)T * sizeof(sampler_t *));
    for (int t = 0; t < T; t++) S[t] = sampler_new(g, p->seed, (uint64_t)t + 1);

    if (p->fixed_samples > 0) {
        /* deterministic mode: sample i is seeded from (seed, i) -> identical counts to S1 */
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
    int64_t Q = kadabra_check_every(p, r->omega);      /* samples per epoch */

    int64_t taken = 0, quota = r->pilot, tau = 0;
    int stop = 0, fail_flag = 0;
    double t2 = 0, t_check = 0;

    #pragma omp parallel num_threads(T)
    {
        int t = omp_get_thread_num();
        sampler_t *s = S[t]; uint32_t *fr = frame[t];
        int phase = 0;          /* private: 0 = pilot, 1 = adaptive (all threads switch together) */
        for (;;) {
            /* ---- sampling: grab sample slots from the shared epoch counter ---- */
            for (;;) {
                int64_t my;
                #pragma omp atomic capture
                my = taken++;
                if (my >= quota) break;
                int32_t len = sampler_sample(s);
                for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
            }
            #pragma omp barrier
            /* ---- merge frames: each thread sums a slice of vertices ---- */
            #pragma omp for schedule(static)
            for (int32_t v = 0; v < n; v++) {
                uint32_t sum = 0;
                for (int k = 0; k < T; k++) { sum += frame[k][v]; frame[k][v] = 0; }
                count[v] += (double)sum;
            }
            if (phase == 0) {
                /* ---- end of pilot: per-vertex budgets, then fresh counts ---- */
                #pragma omp single
                {
                    for (int32_t v = 0; v < n; v++) count[v] /= (double)r->pilot;
                    kadabra_compute_delta(count, n, p->lambda, p->delta, L);
                    memset(count, 0, (size_t)n * sizeof(double));
                    t2 = omp_get_wtime(); r->t_pilot = t2 - t1;
                    tau = 0; taken = 0;
                    quota = Q < r->omega ? Q : r->omega;
                }
                phase = 1;
                continue;
            }
            /* ---- stopping rule ---- */
            #pragma omp single
            { tau += quota; fail_flag = 0; }
            double c0 = omp_get_wtime();
            int done;
            if (tau >= r->omega) done = 1;
            else if (p->topk > 0) {
                #pragma omp single copyprivate(done)
                done = kadabra_should_stop(count, n, tau, r->omega, L, p->lambda, p->topk);
            } else {
                done = !abs_fail_parallel(count, n, (double)tau, (double)r->omega, L, p->lambda, &fail_flag);
            }
            #pragma omp single
            {
                t_check += omp_get_wtime() - c0;
                stop = done;
                if (done && tau < r->omega) r->stopped_early = 1;
                taken = 0;
                int64_t left = r->omega - tau;
                quota = Q < left ? Q : left;
            }
            if (stop) break;
        }
    }
    double t3 = omp_get_wtime();
    r->tau = tau; r->t_check = t_check; r->t_sample = (t3 - t2) - t_check; r->t_total = t3 - t0;
    for (int t = 0; t < T; t++) r->edges_visited += S[t]->edges_visited;
    for (int32_t v = 0; v < n; v++) count[v] /= (double)tau;
    r->bc = count;
    for (int t = 0; t < T; t++) sampler_free(S[t]);
    free(S); free_frames(frame, T); free(L);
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
