#ifndef KADABRA_H
#define KADABRA_H
#include <stdint.h>
#include "graph.h"

typedef struct {
    double   lambda;        /* absolute error                               */
    double   delta;         /* failure probability                          */
    int32_t  topk;          /* 0 = absolute-error mode, k > 0 = top-k mode  */
    uint64_t seed;
    int64_t  check_every;   /* samples between stopping checks              */
    double   pilot_frac;    /* pilot samples = pilot_frac * omega           */
    int64_t  det_samples;   /* > 0: deterministic mode (test T5). Exactly this many
                               samples after the pilot, no adaptive stop; sample k
                               always uses RNG stream det_stream(k), so S1, P1 and P2
                               must give identical counts for any thread count.     */
} kadabra_params_t;

typedef struct {
    double  *bc;            /* estimates, length n                          */
    int64_t  vd_bound, omega, pilot, tau;
    int      stopped_early; /* 1 = adaptive rule fired, 0 = reached omega   */
    double   t_diam, t_pilot, t_sample, t_check, t_total;   /* seconds      */
    uint64_t edges_visited;
    /* parallel versions (S1 leaves these at their defaults) */
    int      threads;
    int64_t  drawn;         /* samples drawn after the pilot, incl. discarded ones   */
    int64_t  checks;        /* stopping-rule evaluations (= epochs merged in P2)    */
    double   t_lock;        /* P1: mean time per thread spent waiting for the lock  */
    double   t_merge;       /* P2: time thread 0 spent merging frames               */
} kadabra_result_t;

/* Deterministic-mode stream for global sample index k (pilot: k < pilot, then main). */
static inline uint64_t det_stream(int64_t k) { return (1ULL << 40) + (uint64_t)k; }

void kadabra_default_params(kadabra_params_t *p);

/* --- building blocks shared with the parallel versions --- */
int64_t kadabra_vd_bound(const graph_t *g);
int64_t kadabra_omega(int64_t vd, double lambda, double delta);
/* Per-vertex failure budgets from pilot estimates (log(1/delta_v) is stored). */
void    kadabra_compute_delta(const double *bhat, int32_t n, double lambda, double delta,
                              double *log_inv_delta);
double  kadabra_f(double bt, double log_inv_dl, double omega, double tau);
double  kadabra_g(double bt, double log_inv_du, double omega, double tau);
/* Stopping rule on raw counts after tau samples. */
int     kadabra_should_stop(const double *count, int32_t n, int64_t tau, int64_t omega,
                            const double *log_inv_delta, double lambda, int32_t topk);

/* Sequential KADABRA (S1). */
void kadabra_seq(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r);

/* Shared-memory versions (src/kadabra_omp.c); thread count from OMP_NUM_THREADS.
 * P1: one shared count array, every sample added inside omp critical (as the original code).
 * P2: private per-thread frames, epoch-based merge by thread 0, no locks (Euro-Par 2019 idea). */
void kadabra_p1(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r);
void kadabra_p2(const graph_t *g, const kadabra_params_t *p, kadabra_result_t *r);

/* Helpers shared by S1/P1/P2. */
int64_t kadabra_check_every(const kadabra_params_t *p, int64_t omega);
#endif
