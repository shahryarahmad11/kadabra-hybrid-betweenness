/* kadabra_mpi: hybrid MPI + OpenMP KADABRA across machines (Phase 4).
 *
 *   one MPI process per machine, T OpenMP threads each, MPI_THREAD_FUNNELED
 *   (only the master thread calls MPI; the other threads keep sampling).
 *
 *   H1  baseline in the style of van der Grinten & Meyerhenke (IPDPS 2020):
 *       equal sample quota per node, the FULL count vector (n values) is reduced
 *       at every stopping check.
 *   H2  + C2: communication-reduced check. Only the counts of a tracked set of
 *       about 2*sqrt(m) vertices (chosen from the pilot), the sample count and each
 *       node's largest untracked count are reduced. Because the error bounds grow with
 *       the estimate and with log(1/delta_v), the sum of the per-node maxima bounds
 *       every untracked vertex; if that bound is not yet tight a full check is done,
 *       so the guarantee is never weakened.
 *   H3  + C3: sample quota per node proportional to its measured sampling rate.
 *   Only rank 0 evaluates the stopping rule and broadcasts the decision, so nodes with
 *   different CPUs (ARM Mac, x86 laptops) can never disagree because of floating-point
 *   differences.
 *   -P  C4: protocol for the check: allreduce | iallreduce | ibarrier
 *       (ibarrier = IPDPS: post MPI_Ibarrier, keep sampling until every node has
 *        finished its quota, then MPI_Reduce to rank 0 and broadcast the decision;
 *        iallreduce = post the reduction, keep sampling for the next epoch meanwhile).
 *   -N  deterministic mode: exactly N samples, sample i seeded from (seed, i);
 *       the result must be byte-identical to S1/P1/P2 with the same -N and -s.
 *
 * usage: mpirun ... kadabra_mpi -v h1|h2|h3 -g graph [-d] [-l lambda] [-e delta]
 *        [-k topk] [-s seed] [-t threads] [-P protocol] [-c samples_per_epoch]
 *        [-N fixed] [-o scores.txt]                                                */
#include "graph.h"
#include "kadabra.h"
#include "sampler.h"
#include "io_util.h"
#include <mpi.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CACHE_LINE 64
typedef struct { int64_t v; char pad[CACHE_LINE - sizeof(int64_t)]; } padded_i64;
enum { PROTO_ALLREDUCE, PROTO_IALLREDUCE, PROTO_IBARRIER };
static const char *proto_name[] = { "allreduce", "iallreduce", "ibarrier" };

static int rank, nprocs;

/* ---------------------------------------------------------------- graph broadcast */
static graph_t *graph_bcast(graph_t *g) {
    int64_t hdr[3] = {0, 0, 0};
    if (rank == 0) { hdr[0] = g->n; hdr[1] = g->m; hdr[2] = g->directed; }
    MPI_Bcast(hdr, 3, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        g = calloc(1, sizeof(graph_t));
        g->n = (int32_t)hdr[0]; g->m = hdr[1]; g->directed = (int)hdr[2];
        g->out_off = malloc((size_t)(g->n + 1) * sizeof(int64_t));
        g->out_adj = malloc((size_t)(g->m ? g->m : 1) * sizeof(int32_t));
        g->orig_id = malloc((size_t)g->n * sizeof(int64_t));
        if (g->directed) {
            g->in_off = malloc((size_t)(g->n + 1) * sizeof(int64_t));
            g->in_adj = malloc((size_t)(g->m ? g->m : 1) * sizeof(int32_t));
        } else { g->in_off = g->out_off; g->in_adj = g->out_adj; }
    }
    MPI_Bcast(g->out_off, g->n + 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(g->out_adj, (int)g->m, MPI_INT32_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(g->orig_id, g->n, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (g->directed) {
        MPI_Bcast(g->in_off, g->n + 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
        MPI_Bcast(g->in_adj, (int)g->m, MPI_INT32_T, 0, MPI_COMM_WORLD);
    }
    return g;
}

/* ---------------------------------------------------------------- error bounds (no clamping) */
static inline double err_f(double bt, double L, double om, double tau) {
    double tmp = om / tau - 1.0 / 3.0;
    return L / tau * (-tmp + sqrt(tmp * tmp + 2.0 * bt * om / L));
}
static inline double err_g(double bt, double L, double om, double tau) {
    double tmp = om / tau + 1.0 / 3.0;
    return L / tau * (tmp + sqrt(tmp * tmp + 2.0 * bt * om / L));
}

/* Stop test on a subset of vertices (ids[0..k) with counts c[] and log-budgets L[]),
 * plus an optional outside bound (b_out, L_out) covering all other vertices.
 * returns 1 = stop, 0 = continue, 2 = subset fine but outside bound not tight */
static int subset_stop(const uint64_t *c, const double *Lsub, int64_t k, double tau, double om,
                       double lambda, int32_t topk, int has_out, double b_out, double L_out) {
    if (topk <= 0) {
        for (int64_t i = 0; i < k; i++) {
            double bt = (double)c[i] / tau;
            if (kadabra_g(bt, Lsub[i], om, tau) > lambda || kadabra_f(bt, Lsub[i], om, tau) > lambda) return 0;
        }
        if (has_out && (err_g(b_out, L_out, om, tau) > lambda || err_f(b_out, L_out, om, tau) > lambda)) return 2;
        return 1;
    }
    /* top-k: indices of the topk largest counts in the subset */
    int32_t K = topk < k ? topk : (int32_t)k;
    int64_t *top = malloc((size_t)K * sizeof(int64_t));
    char *in = calloc((size_t)k, 1);
    for (int32_t j = 0; j < K; j++) {
        int64_t best = -1;
        for (int64_t i = 0; i < k; i++) if (!in[i] && (best < 0 || c[i] > c[best])) best = i;
        top[j] = best; in[best] = 1;
    }
    double maxU = 0; int64_t arg = -1;
    for (int64_t i = 0; i < k; i++) {
        if (in[i]) continue;
        double bt = (double)c[i] / tau, U = bt + kadabra_g(bt, Lsub[i], om, tau);
        if (U > maxU) { maxU = U; arg = i; }
    }
    double outU = has_out ? b_out + err_g(b_out, L_out, om, tau) : 0.0;
    int out_dominates = has_out && outU > maxU;
    int ok = 1, need_full = 0;
    for (int32_t j = 0; j < K && ok; j++) {
        int64_t v = top[j];
        double bv = (double)c[v] / tau;
        double Lv = bv - kadabra_f(bv, Lsub[v], om, tau), Uv = bv + kadabra_g(bv, Lsub[v], om, tau);
        double Unext; int tight_next;
        if (j + 1 < K) {
            int64_t w = top[j + 1]; double bw = (double)c[w] / tau;
            Unext = bw + kadabra_g(bw, Lsub[w], om, tau);
            tight_next = kadabra_g(bw, Lsub[w], om, tau) <= lambda && kadabra_f(bw, Lsub[w], om, tau) <= lambda;
        } else if (out_dominates) {
            Unext = outU;
            tight_next = err_g(b_out, L_out, om, tau) <= lambda && err_f(b_out, L_out, om, tau) <= lambda;
        } else {
            Unext = maxU;
            tight_next = 1;
            if (arg >= 0) { double bw = (double)c[arg] / tau;
                tight_next = kadabra_g(bw, Lsub[arg], om, tau) <= lambda && kadabra_f(bw, Lsub[arg], om, tau) <= lambda; }
        }
        int separated = Lv > Unext;
        int tight = (Uv - bv <= lambda) && (bv - Lv <= lambda) && tight_next;
        ok = separated || tight;
        if (!ok && j + 1 == K && out_dominates) need_full = 1;
    }
    free(top); free(in);
    if (ok) return 1;
    return need_full ? 2 : 0;
}


static const uint64_t *sort_key;
static int cmp_by_key_desc(const void *a, const void *b) {
    uint64_t x = sort_key[*(const int32_t *)a], y = sort_key[*(const int32_t *)b];
    if (x != y) return x < y ? 1 : -1;
    return (*(const int32_t *)a > *(const int32_t *)b) - (*(const int32_t *)a < *(const int32_t *)b);
}

/* ---------------------------------------------------------------- main */
int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (provided < MPI_THREAD_FUNNELED && rank == 0) fprintf(stderr, "warning: MPI_THREAD_FUNNELED not provided\n");

    const char *gpath = NULL, *out = NULL, *ver = "h3";
    int directed = 0, proto = PROTO_IBARRIER;
    kadabra_params_t p; kadabra_default_params(&p);
    int opt;
    while ((opt = getopt(argc, argv, "g:dl:e:k:s:c:o:N:v:t:P:")) != -1) {
        switch (opt) {
            case 'g': gpath = optarg; break;
            case 'd': directed = 1; break;
            case 'l': p.lambda = atof(optarg); break;
            case 'e': p.delta = atof(optarg); break;
            case 'k': p.topk = atoi(optarg); break;
            case 's': p.seed = strtoull(optarg, NULL, 10); break;
            case 'c': p.check_every = atoll(optarg); break;
            case 'o': out = optarg; break;
            case 'N': p.fixed_samples = atoll(optarg); break;
            case 'v': ver = optarg; break;
            case 't': p.threads = atoi(optarg); break;
            case 'P': proto = !strcmp(optarg, "allreduce") ? PROTO_ALLREDUCE
                            : !strcmp(optarg, "iallreduce") ? PROTO_IALLREDUCE : PROTO_IBARRIER; break;
            default:
                if (rank == 0) fprintf(stderr, "usage: kadabra_mpi -v h1|h2|h3 -g graph [-d] [-l] [-e] [-k] [-s] [-t] "
                                               "[-P allreduce|iallreduce|ibarrier] [-c] [-N] [-o]\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (!gpath) { if (rank == 0) fprintf(stderr, "missing -g\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int vnum = (ver[1] == '1') ? 1 : (ver[1] == '2') ? 2 : 3;
    int reduced = vnum >= 2, rate_split = vnum >= 3;
    int T = p.threads > 0 ? p.threads : omp_get_max_threads();
    p.threads = T;
    char host[64]; gethostname(host, sizeof host); host[63] = 0;

    /* ---- rank 0 loads the graph and broadcasts it ---- */
    double t0 = MPI_Wtime();
    graph_t *g = NULL;
    if (rank == 0) { g = graph_load(gpath, directed); if (!g) MPI_Abort(MPI_COMM_WORLD, 1); }
    double t_load = MPI_Wtime() - t0;
    MPI_Barrier(MPI_COMM_WORLD);
    double tb = MPI_Wtime();
    g = graph_bcast(g);
    double t_bcast = MPI_Wtime() - tb;
    int32_t n = g->n;

    sampler_t **S = malloc((size_t)T * sizeof(sampler_t *));
    for (int t = 0; t < T; t++) S[t] = sampler_new(g, p.seed, (uint64_t)rank * 1000 + t + 1);
    size_t fbytes = ((size_t)n * sizeof(uint32_t) + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
    uint32_t **frame = malloc((size_t)T * sizeof(uint32_t *));
    for (int t = 0; t < T; t++) { frame[t] = aligned_alloc(CACHE_LINE, fbytes); memset(frame[t], 0, fbytes); }
    padded_i64 *nsamp = aligned_alloc(CACHE_LINE, (size_t)T * sizeof(padded_i64));   /* samples in frame[t] */
    for (int t = 0; t < T; t++) nsamp[t].v = 0;
    uint64_t *cum  = calloc((size_t)n, sizeof(uint64_t));      /* this node: all merged samples   */
    uint64_t *lc   = calloc((size_t)n, sizeof(uint64_t));      /* this node: current epoch        */
    uint64_t *gcum = calloc((size_t)n, sizeof(uint64_t));      /* rank 0: global cumulative (H1)  */
    char vname[32];
    snprintf(vname, sizeof vname, "H%d%s", vnum, p.fixed_samples > 0 ? "-det" : "");
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    /* ================= deterministic mode: fixed sample set, identical to S1/P1/P2 ================= */
    if (p.fixed_samples > 0) {
        int64_t N = p.fixed_samples;
        int64_t lo = N * rank / nprocs, hi = N * (rank + 1) / nprocs;
        #pragma omp parallel num_threads(T)
        {
            int t = omp_get_thread_num();
            #pragma omp for schedule(dynamic, 64)
            for (int64_t i = lo; i < hi; i++) {
                sampler_reseed(S[t], p.seed, (uint64_t)i);
                int32_t len = sampler_sample(S[t]);
                for (int32_t j = 0; j < len; j++) frame[t][S[t]->path[j]]++;
            }
            #pragma omp for schedule(static)
            for (int32_t v = 0; v < n; v++) { uint64_t s = 0; for (int k = 0; k < T; k++) s += frame[k][v]; cum[v] = s; }
        }
        MPI_Reduce(cum, gcum, n, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
        double t_end = MPI_Wtime();
        if (rank == 0) {
            double *bc = malloc((size_t)n * sizeof(double));
            for (int32_t v = 0; v < n; v++) bc[v] = (double)gcum[v] / (double)N;
            printf("RESULT version=%s procs=%d threads=%d graph=%s directed=%d n=%d arcs=%lld seed=%llu tau=%lld "
                   "t_load=%.4f t_bcast=%.4f t_total=%.4f\n", vname, nprocs, T, gpath, directed, n, (long long)g->m,
                   (unsigned long long)p.seed, (long long)N, t_load, t_bcast, t_end - t_start);
            if (out) write_scores(out, g, bc);
            free(bc);
        }
        MPI_Finalize();
        return 0;
    }

    /* ================= adaptive mode ================= */
    int64_t vd = 0;
    if (rank == 0) vd = kadabra_vd_bound(g);
    MPI_Bcast(&vd, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    int64_t omega = kadabra_omega(vd, p.lambda, p.delta);
    double t_diam = MPI_Wtime() - t_start;
    int64_t pilot = (int64_t)(p.pilot_frac * (double)omega); if (pilot < nprocs) pilot = nprocs;
    int64_t Q = kadabra_check_every(&p, omega);           /* samples per epoch, whole cluster */

    double *L = malloc((size_t)n * sizeof(double));
    double *rates = malloc((size_t)nprocs * sizeof(double));
    int64_t *myq = malloc((size_t)nprocs * sizeof(int64_t));
    int32_t *tr = NULL; int64_t ntr = 0; double *Ltr = NULL; uint64_t *ctr = NULL; char *is_tr = NULL;
    double L_out = 0;
    int msg_len = 0; uint64_t *msg = NULL, *res = NULL;

    /* shared loop state */
    int64_t taken = 0, quota = 0, tau = 0, local_samples = 0, checks = 0, full_checks = 0;
    int stop = 0, stopped_early = 0, flag_done = 0;
    double bytes_sent = 0, t_comm = 0, t_check = 0, t_pilot = 0;
    MPI_Request req = MPI_REQUEST_NULL;
    double tp0 = MPI_Wtime();

    #pragma omp parallel num_threads(T)
    {
        int t = omp_get_thread_num();
        sampler_t *s = S[t]; uint32_t *fr = frame[t];

        /* ---------- pilot: equal share per node; also measures each node's rate ---------- */
        #pragma omp master
        { quota = pilot / nprocs + (rank < pilot % nprocs); taken = 0; }
        #pragma omp barrier
        double ts = omp_get_wtime();
        for (;;) {
            int64_t my;
            #pragma omp atomic capture
            my = taken++;
            if (my >= quota) break;
            int32_t len = sampler_sample(s);
            for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int32_t v = 0; v < n; v++) {
            uint64_t sum = 0;
            for (int k = 0; k < T; k++) { sum += frame[k][v]; frame[k][v] = 0; }
            lc[v] = sum;
        }
        #pragma omp master
        {
            double my_rate = (double)quota / (omp_get_wtime() - ts);
            MPI_Allgather(&my_rate, 1, MPI_DOUBLE, rates, 1, MPI_DOUBLE, MPI_COMM_WORLD);
            MPI_Allreduce(lc, gcum, n, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);   /* pilot counts, once */
            double *bhat = malloc((size_t)n * sizeof(double));
            for (int32_t v = 0; v < n; v++) bhat[v] = (double)gcum[v] / (double)pilot;
            kadabra_compute_delta(bhat, n, p.lambda, p.delta, L);
            free(bhat);
            /* sample quota per node and epoch: equal (H1, H2) or proportional to pilot rate (H3) */
            double rsum = 0; for (int r = 0; r < nprocs; r++) rsum += rates[r];
            int64_t assigned = 0;
            for (int r = 0; r < nprocs; r++) {
                myq[r] = rate_split ? (int64_t)floor((double)Q * rates[r] / rsum) : Q / nprocs;
                if (myq[r] < 1) myq[r] = 1;
                assigned += myq[r];
            }
            myq[0] += Q - assigned; if (myq[0] < 1) myq[0] = 1;
            if (reduced) {
                /* tracked set: about 2*sqrt(m) vertices with the largest pilot counts */
                ntr = (int64_t)(2.0 * sqrt((double)g->m));
                if (p.topk > 0 && ntr < 4 * (int64_t)p.topk) ntr = 4 * (int64_t)p.topk;
#ifdef KADABRA_TEST_NTR
                ntr = KADABRA_TEST_NTR;                 /* test hook: force a tiny tracked set */
#endif
                if (ntr > n) ntr = n;
                int32_t *idx = malloc((size_t)n * sizeof(int32_t));
                for (int32_t v = 0; v < n; v++) idx[v] = v;
                sort_key = gcum;
                qsort(idx, (size_t)n, sizeof(int32_t), cmp_by_key_desc);
                tr = malloc((size_t)ntr * sizeof(int32_t));
                Ltr = malloc((size_t)ntr * sizeof(double));
                ctr = calloc((size_t)ntr, sizeof(uint64_t));
                is_tr = calloc((size_t)n, 1);
                for (int64_t i = 0; i < ntr; i++) { tr[i] = idx[i]; is_tr[idx[i]] = 1; Ltr[i] = L[idx[i]]; }
                free(idx);
                for (int32_t v = 0; v < n; v++) if (!is_tr[v] && L[v] > L_out) L_out = L[v];
                msg_len = (int)ntr + 2;                 /* tracked counts | samples | untracked max */
            } else {
                msg_len = n + 1;                        /* all counts | samples */
            }
            msg = calloc((size_t)msg_len, sizeof(uint64_t));
            res = calloc((size_t)msg_len, sizeof(uint64_t));
            memset(gcum, 0, (size_t)n * sizeof(uint64_t));
            t_pilot = MPI_Wtime() - tp0;
            quota = myq[rank]; taken = 0;
        }
        #pragma omp barrier

        /* ---------- adaptive epochs ---------- */
        for (;;) {
            /* 1. sample this node's quota */
            for (;;) {
                int64_t my;
                #pragma omp atomic capture
                my = taken++;
                if (my >= quota) break;
                int32_t len = sampler_sample(s);
                for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
                nsamp[t].v++;
            }
            #pragma omp barrier

            /* 2. ibarrier (IPDPS): keep sampling until every node has finished its quota */
            if (proto == PROTO_IBARRIER) {
                #pragma omp master
                { t_comm -= MPI_Wtime(); MPI_Ibarrier(MPI_COMM_WORLD, &req); flag_done = 0; }
                #pragma omp barrier
                for (;;) {
                    int d;
                    #pragma omp master
                    { int f = 0; MPI_Test(&req, &f, MPI_STATUS_IGNORE); if (f) { flag_done = 1; } }
                    #pragma omp atomic read
                    d = flag_done;
                    if (d) break;
                    int32_t len = sampler_sample(s);
                    for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
                    nsamp[t].v++;
                }
                #pragma omp barrier
                #pragma omp master
                { t_comm += MPI_Wtime(); }
            }

            /* 3. merge frames into this node's epoch counts */
            #pragma omp for schedule(static)
            for (int32_t v = 0; v < n; v++) {
                uint32_t sum = 0;
                for (int k = 0; k < T; k++) { sum += frame[k][v]; frame[k][v] = 0; }
                cum[v] += sum; lc[v] = sum;
            }

            /* 4. build the message and start / do the reduction */
            #pragma omp master
            {
                int64_t my_tau = 0;
                for (int k = 0; k < T; k++) { my_tau += nsamp[k].v; nsamp[k].v = 0; }
                local_samples += my_tau;
                if (reduced) {
                    uint64_t umax = 0;
                    for (int32_t v = 0; v < n; v++) if (!is_tr[v] && cum[v] > umax) umax = cum[v];
                    for (int64_t i = 0; i < ntr; i++) msg[i] = lc[tr[i]];
                    msg[ntr] = (uint64_t)my_tau; msg[ntr + 1] = umax;
                } else {
                    memcpy(msg, lc, (size_t)n * sizeof(uint64_t));
                    msg[n] = (uint64_t)my_tau;
                }
                double c0 = MPI_Wtime();
                if (proto == PROTO_ALLREDUCE)
                    MPI_Allreduce(msg, res, msg_len, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                else if (proto == PROTO_IALLREDUCE)
                    { MPI_Iallreduce(msg, res, msg_len, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD, &req); flag_done = 0; }
                else
                    MPI_Reduce(msg, res, msg_len, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
                t_comm += MPI_Wtime() - c0;
                bytes_sent += 8.0 * msg_len;
                checks++;
                taken = 0;
            }
            #pragma omp barrier

            /* iallreduce: keep sampling (counted in the NEXT epoch) while the reduction runs */
            if (proto == PROTO_IALLREDUCE) {
                #pragma omp master
                { t_comm -= MPI_Wtime(); }
                for (;;) {
                    int d;
                    #pragma omp master
                    { int f = 0; MPI_Test(&req, &f, MPI_STATUS_IGNORE); if (f) flag_done = 1; }
                    #pragma omp atomic read
                    d = flag_done;
                    if (d) break;
                    int32_t len = sampler_sample(s);
                    for (int32_t j = 0; j < len; j++) fr[s->path[j]]++;
                    nsamp[t].v++;
                }
                #pragma omp barrier
                #pragma omp master
                { t_comm += MPI_Wtime(); }
            }

            /* 5. rank 0 decides, everybody follows */
            #pragma omp master
            {
                double c0 = MPI_Wtime();
                int64_t pack[2] = { 0, 0 };            /* decision (0 go on, 1 stop, 2 full check), tau */
                if (rank == 0) {
                    int decision;
                    if (reduced) {
                        for (int64_t i = 0; i < ntr; i++) ctr[i] += res[i];
                        tau += (int64_t)res[ntr];
                        double b_out = (double)res[ntr + 1] / (double)tau;
                        decision = (tau >= omega) ? 1
                                 : subset_stop(ctr, Ltr, ntr, (double)tau, (double)omega, p.lambda, p.topk,
                                               ntr < n, b_out, L_out);
                    } else {
                        for (int32_t v = 0; v < n; v++) gcum[v] += res[v];
                        tau += (int64_t)res[n];
                        if (tau >= omega) decision = 1;
                        else {
                            double *cnt = malloc((size_t)n * sizeof(double));
                            for (int32_t v = 0; v < n; v++) cnt[v] = (double)gcum[v];
                            decision = kadabra_should_stop(cnt, n, tau, omega, L, p.lambda, p.topk);
                            free(cnt);
                        }
                    }
                    pack[0] = decision; pack[1] = tau;
                }
                MPI_Bcast(pack, 2, MPI_INT64_T, 0, MPI_COMM_WORLD);
                int decision = (int)pack[0]; tau = pack[1];
                if (decision == 2) {
                    /* untracked bound not yet tight: one exact full check (never weakens the guarantee) */
                    MPI_Reduce(cum, gcum, n, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
                    bytes_sent += 8.0 * n; full_checks++;
                    if (rank == 0) {
                        /* cum may include samples taken during an iallreduce overlap; use their true total */
                        uint64_t tot = 0; (void)tot;
                        double *cnt = malloc((size_t)n * sizeof(double));
                        for (int32_t v = 0; v < n; v++) cnt[v] = (double)gcum[v];
                        decision = kadabra_should_stop(cnt, n, tau, omega, L, p.lambda, p.topk);
                        free(cnt);
                        memset(gcum, 0, (size_t)n * sizeof(uint64_t));
                    }
                    MPI_Bcast(&decision, 1, MPI_INT, 0, MPI_COMM_WORLD);
                }
                t_check += MPI_Wtime() - c0;
                if (decision == 1) { stop = 1; stopped_early = (tau < omega); }
                else {
                    int64_t left = omega - tau;
                    quota = myq[rank];
                    if (left < Q) quota = (int64_t)ceil((double)quota * (double)left / (double)Q);
                    if (quota < 1) quota = 1;
                }
            }
            #pragma omp barrier
            if (stop) break;
        }
    }
    double t_end = MPI_Wtime();

    /* ---- final counts on rank 0: every merged sample of every node ---- */
    MPI_Reduce(cum, gcum, n, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    int64_t total = 0;
    MPI_Reduce(&local_samples, &total, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    int64_t *all_samples = malloc((size_t)nprocs * sizeof(int64_t));
    MPI_Gather(&local_samples, 1, MPI_INT64_T, all_samples, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    char *hosts = malloc((size_t)nprocs * 64);
    MPI_Gather(host, 64, MPI_CHAR, hosts, 64, MPI_CHAR, 0, MPI_COMM_WORLD);
    int *allT = malloc((size_t)nprocs * sizeof(int));
    MPI_Gather(&T, 1, MPI_INT, allT, 1, MPI_INT, 0, MPI_COMM_WORLD);
    double max_comm = 0;
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double *bc = malloc((size_t)n * sizeof(double));
        for (int32_t v = 0; v < n; v++) bc[v] = (double)gcum[v] / (double)total;
        char shares[1024] = "", rbuf[512] = "", nodes[512] = "";
        for (int r = 0; r < nprocs; r++) {
            char tmp[128];
            snprintf(tmp, sizeof tmp, "%s%s", r ? "+" : "", hosts + 64 * r);
            strncat(nodes, tmp, sizeof nodes - strlen(nodes) - 1);
            snprintf(tmp, sizeof tmp, "%s%s/%dT:%lld", r ? "," : "", hosts + 64 * r, allT[r], (long long)all_samples[r]);
            strncat(shares, tmp, sizeof shares - strlen(shares) - 1);
            snprintf(tmp, sizeof tmp, "%s%.0f", r ? "," : "", rates[r]);
            strncat(rbuf, tmp, sizeof rbuf - strlen(rbuf) - 1);
        }
        double tot = t_end - t_start;
        printf("RESULT version=%s procs=%d nodes=%s threads=%d protocol=%s split=%s epoch=%lld graph=%s directed=%d n=%d arcs=%lld "
               "lambda=%g delta=%g topk=%d seed=%llu vd=%lld omega=%lld pilot=%lld tau=%lld early=%d "
               "checks=%lld full_checks=%lld bytes_per_check=%d bytes_sent_per_node=%.0f "
               "t_load=%.4f t_bcast=%.4f t_diam=%.4f t_pilot=%.4f t_comm=%.4f t_check=%.4f t_total=%.4f "
               "samples_per_s=%.1f node_samples=%s pilot_rates=%s\n",
               vname, nprocs, nodes, T, proto_name[proto], rate_split ? "rate" : "equal", (long long)Q, gpath, directed, n,
               (long long)g->m, p.lambda, p.delta, p.topk, (unsigned long long)p.seed, (long long)vd,
               (long long)omega, (long long)pilot, (long long)total, stopped_early,
               (long long)checks, (long long)full_checks, 8 * msg_len, bytes_sent,
               t_load, t_bcast, t_diam, t_pilot, max_comm, t_check, tot,
               (double)(total + pilot) / tot, shares, rbuf);
        if (out) write_scores(out, g, bc);
        free(bc);
    }
    MPI_Finalize();
    return 0;
}
