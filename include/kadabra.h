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
} kadabra_params_t;

typedef struct {
    double  *bc;            /* estimates, length n                          */
    int64_t  vd_bound, omega, pilot, tau;
    int      stopped_early; /* 1 = adaptive rule fired, 0 = reached omega   */
    double   t_diam, t_pilot, t_sample, t_check, t_total;   /* seconds      */
    uint64_t edges_visited;
} kadabra_result_t;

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
#endif
