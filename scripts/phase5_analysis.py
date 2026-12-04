#!/usr/bin/env python3
"""Phase 5: analysis of all measured results -> figures, LaTeX tables and a findings file.

Reads the raw RESULT/COMPARE logs already in the repository:
  results/phase1/            S0 (exact Brandes, 1 and 10 threads) and S1 (sequential KADABRA)
  results/facebook/          S1 + S0 on each machine (single-core rate per machine)
  results/phase3/            S1, P1 (lock) and P2 (async frames), T = 1..10, 4 configurations
  results/phase3_barrier_p2/ the first P2 design (barrier per epoch), kept for comparison
  results/phase4/            hybrid MPI+OpenMP H1/H2/H3, protocols, check frequency (3 machines, hotspot)
  results/phase4_scaling/    node scaling rerun, 1-3 machines, --bind-to none (router Wi-Fi)
Writes:
  results/phase5/figures/*.pdf|png, results/phase5/tables/*.tex|csv,
  results/phase5/all_runs.csv, results/phase5/findings.md

usage: python3 scripts/phase5_analysis.py            (run from the repository root)
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "phase5")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# ----------------------------------------------------------------------------- style
# categorical slots 1-3 of the validated reference palette (blue, orange, aqua) + neutral greys;
# every series also gets its own marker / hatch so identity never depends on colour alone (print).
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GREY, DARK, LIGHT = "#8c8c8c", "#191919", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#444444", "ytick.color": "#444444", "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
GRAPHS = [("facebook_combined", "ego-Facebook"), ("soc-Epinions1", "soc-Epinions1 (directed)"),
          ("com-amazon", "com-Amazon")]
GNAME = dict(GRAPHS)
SHORT = {"facebook_combined": "Facebook", "soc-Epinions1": "Epinions", "com-amazon": "Amazon"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- parsing
def kv(line):
    return dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)


NUM = ["n", "arcs", "directed", "lambda", "delta", "topk", "seed", "vd", "omega", "pilot", "tau", "early",
       "t_load", "t_diam", "t_pilot", "t_sample", "t_check", "t_total", "edges_visited", "samples_per_s",
       "procs", "threads", "epoch", "checks", "full_checks", "bytes_per_check", "bytes_sent_per_node",
       "t_bcast", "t_comm", "c_max_abs_err", "c_mean_abs_err", "c_within_lambda"]


def parse(path, phase):
    host = os.path.basename(path).rsplit("_", 1)[-1].replace(".txt", "")
    rows, last = [], None
    for line in open(path, errors="replace"):
        if line.startswith("RESULT"):
            d = kv(line)
            d["phase"] = phase
            d["host"] = host
            d["file"] = os.path.relpath(path, ROOT)
            rows.append(d)
            last = d if not d.get("version", "").endswith("-det") and d.get("version") != "S0" else None
        elif line.startswith("COMPARE") and last is not None:
            last.update({"c_" + k: v for k, v in kv(line).items()})
            last = None
    return rows


rows = []
for path in sorted(glob.glob(os.path.join(RES, "phase1", "*_*.txt"))):
    rows += parse(path, "phase1")
for path in sorted(glob.glob(os.path.join(RES, "facebook", "facebook_*.txt"))):
    rows += parse(path, "facebook")
for path in sorted(glob.glob(os.path.join(RES, "phase3", "*_*.txt"))):
    rows += parse(path, "phase3")
for path in sorted(glob.glob(os.path.join(RES, "phase3_barrier_p2", "*_*.txt"))):
    rows += parse(path, "phase3_barrier")
for path in sorted(glob.glob(os.path.join(RES, "phase4", "*_*.txt"))):
    rows += parse(path, "phase4")
for path in sorted(glob.glob(os.path.join(RES, "phase4_scaling", "*_*.txt"))):
    rows += parse(path, "phase4b")   # rerun with --bind-to none: every node uses all its cores
df = pd.DataFrame(rows)
for c in NUM:
    if c in df:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df["g"] = df["graph"].map(lambda s: os.path.basename(str(s)).split(".")[0])
df.loc[(df.phase == "phase3_barrier") & (df.version == "P2"), "version"] = "P2-barrier"
for c in ["nodes", "protocol", "split", "node_samples", "pilot_rates", "c_topk_overlap"]:
    if c not in df:
        df[c] = np.nan
df["threads"] = df["threads"].fillna(1)
df["samples"] = df["pilot"].fillna(0) + df["tau"]
df["edges_per_sample"] = df["edges_visited"] / df["samples"]
df["err_over_lambda"] = df["c_max_abs_err"] / df["lambda"]


def overlap(s):
    if not isinstance(s, str) or "/" not in s:
        return np.nan
    a, b = s.split("/")
    return float(a) / float(b)


df["topk_overlap_frac"] = df["c_topk_overlap"].map(overlap)


def node_info(s):
    """'lima-ubuntu/10T:123,Surface/4T:45' -> list of (host, threads, samples)."""
    out = []
    if not isinstance(s, str):
        return out
    for part in s.split(","):
        m = re.match(r"(.+)/(\d+)T:(\d+)", part)
        if m:
            out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


df["node_threads"] = df["node_samples"].map(lambda s: "+".join(str(t) for _, t, _ in node_info(s)))
# Phase 4 runs on 1-2 processes were pinned to one core by Open MPI's default binding
df["one_thread_per_proc"] = (df.phase == "phase4") & df.version.str.startswith("H") & (df.procs <= 2)

df.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

adapt = df[~df.version.str.endswith("-det") & (df.version != "S0")].copy()
S0 = df[df.version == "S0"]
med = lambda x: float(np.median(x)) if len(x) else np.nan
F = []   # findings lines


def sel(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


# ----------------------------------------------------------------------------- tables helpers
def tex_table(frame, name, caption, label, colfmt=None, notes=None):
    frame.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    colfmt = colfmt or ("l" + "r" * (len(frame.columns) - 1))
    lines = ["\\begin{table}[t]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule", " & ".join(frame.columns) + " \\\\", "\\midrule"]
    for _, r in frame.iterrows():
        lines.append(" & ".join(str(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\scriptsize {notes}}}")
    lines.append("\\end{table}")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(lines) + "\n")


def fmt_t(x):
    if not np.isfinite(x):
        return "--"
    if x >= 100:
        return f"{x:,.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


# ============================================================================= T1 datasets
t1 = []
for g, name in GRAPHS:
    r = sel(adapt, g=g, version="S1", phase="phase1")
    e = r[r["lambda"] == 0.005]
    t1.append({"Graph": name.replace(" (directed)", ""), "Type": "directed" if r.directed.iloc[0] else "undirected",
               "$n$": f"{int(r.n.iloc[0]):,}", "arcs": f"{int(r.arcs.iloc[0]):,}",
               "VD bound": int(r.vd.iloc[0]), "$\\omega$ ($\\lambda$=0.005)": f"{int(e.omega.iloc[0]):,}"})
tex_table(pd.DataFrame(t1), "t1_datasets", "Datasets (SNAP). Undirected graphs store both arc directions.",
          "tab:datasets", "llrrrr")

# ============================================================================= T3 accuracy
t3 = []
for g, name in GRAPHS:
    r = adapt[(adapt.g == g)]
    a = r[r.topk == 0]
    k10 = r[(r.topk == 10)]
    k100 = r[(r.topk == 100)]
    t3.append({"Graph": SHORT[g], "runs": len(r), "abs.\\ runs within $\\lambda$": f"{int(a.c_within_lambda.sum())}/{len(a)}",
               "max err / $\\lambda$": f"{a.err_over_lambda.max():.2f}",
               "median err / $\\lambda$": f"{a.err_over_lambda.median():.2f}",
               "top-10 overlap": f"{k10.topk_overlap_frac.mean()*100:.1f}\\%",
               "top-100 overlap": f"{k100.topk_overlap_frac.mean()*100:.1f}\\%"})
tex_table(pd.DataFrame(t3), "t3_accuracy",
          "Accuracy of every adaptive run (all versions, machines and configurations) against exact Brandes.",
          "tab:accuracy", "lrrrrrr")
F.append(f"Accuracy: {int(adapt[adapt.topk==0].c_within_lambda.sum())}/{(adapt.topk==0).sum()} absolute-error runs within lambda; "
         f"worst error = {adapt[adapt.topk==0].err_over_lambda.max():.2f} lambda.")

# ============================================================================= F1 accuracy
fig, ax = plt.subplots(figsize=(3.4, 2.2))
order = ["S1", "P1", "P2", "H1", "H2", "H3"]
for i, (g, name) in enumerate(GRAPHS):
    r = adapt[(adapt.g == g) & (adapt.topk == 0) & adapt.version.isin(order)]
    y = r.err_over_lambda.values
    x = i + (np.random.RandomState(1).rand(len(y)) - 0.5) * 0.5
    ax.scatter(x, y, s=5, color=[C1, C2, C3][i], alpha=0.45, linewidths=0)
    ax.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color=DARK, lw=1.2)
ax.axhline(1.0, color=DARK, lw=0.8, ls="--")
ax.text(2.45, 1.0, "guarantee: error $\\leq \\lambda$", va="bottom", ha="right", fontsize=7)
ax.set_xticks(range(3), [SHORT[g] for g, _ in GRAPHS])
ax.set_ylabel("max |error| / $\\lambda$")
ax.set_ylim(0, 1.1)
ax.set_title(f"All {int((adapt.topk==0).sum())} absolute-error runs vs exact Brandes", loc="left")
save(fig, "f1_accuracy")

# ============================================================================= early stopping
t_es = []
for g, name in GRAPHS:
    for lam in [0.01, 0.005]:
        r = sel(adapt, g=g, version="S1", phase="phase3", topk=0)
        r = r[r["lambda"] == lam]
        t_es.append({"Graph": SHORT[g], "lambda": lam, "omega": int(r.omega.iloc[0]),
                     "tau/omega": med(r.tau / r.omega)})
es = pd.DataFrame(t_es)
F.append("Early stopping (S1, median tau/omega): " + "; ".join(
    f"{r.Graph} lambda={r['lambda']}: {r['tau/omega']:.2f}" for _, r in es.iterrows()))

# ============================================================================= F2 exact vs approximate
fig, ax = plt.subplots(figsize=(3.4, 2.3))
labels = ["S0 exact\n1 thread", "S0 exact\n10 threads", "S1 KADABRA\n1 core", "P2 KADABRA\n10 threads"]
w = 0.26
t_ex = []
for i, (g, name) in enumerate(GRAPHS):
    s0_1 = med(sel(S0, g=g).query("threads==1").t_total)
    s0_10 = med(sel(S0, g=g).query("threads==10").t_total)
    s1 = med(sel(adapt, g=g, version="S1", phase="phase3", topk=0).query("`lambda`==0.005").t_total)
    p2 = med(sel(adapt, g=g, version="P2", phase="phase3", topk=0).query("`lambda`==0.005 and threads==10").t_total)
    vals = [s0_1, s0_10, s1, p2]
    t_ex.append({"Graph": SHORT[g], "S0 1T (s)": fmt_t(s0_1), "S0 10T (s)": fmt_t(s0_10),
                 "S1 (s)": fmt_t(s1), "P2 10T (s)": fmt_t(p2), "S0 1T / S1": f"{s0_1/s1:,.2f}$\\times$" if s0_1/s1 < 10 else f"{s0_1/s1:,.0f}$\\times$",
                 "S0 1T / P2": f"{s0_1/p2:,.1f}$\\times$" if s0_1/p2 < 10 else f"{s0_1/p2:,.0f}$\\times$"})
    F.append(f"{SHORT[g]}: exact S0 1T {s0_1:.1f}s, S0 10T {s0_10:.1f}s, S1 {s1:.2f}s, P2-10T {p2:.3f}s "
             f"-> S0-1T/S1 = {s0_1/s1:.2f}, S0-1T/P2 = {s0_1/p2:.1f}")
    for j, v in enumerate(vals):
        ax.bar(i + (j - 1.5) * w * 0.8, v, w * 0.8, color=[GREY, LIGHT, C1, C3][j],
               edgecolor="white", linewidth=0.5, label=labels[j] if i == 0 else None,
               hatch=["", "///", "", ".."][j])
ax.set_yscale("log")
ax.set_xticks(range(3), [SHORT[g] for g, _ in GRAPHS])
ax.set_ylabel("time (s, log scale)")
ax.set_title("Exact Brandes vs KADABRA ($\\lambda$=0.005)", loc="left")
ax.legend(ncol=2, loc="upper left", fontsize=6.5, bbox_to_anchor=(0, 1.0))
ax.set_ylim(0.03, 4e5)
save(fig, "f2_exact_vs_kadabra")
tex_table(pd.DataFrame(t_ex), "t2_exact_vs_kadabra",
          "Exact Brandes (S0) against KADABRA, Mac (M2 Pro), $\\lambda=0.005$, $\\delta=0.1$; medians of 5 runs.",
          "tab:exact", "lrrrrrr")

# ============================================================================= F3 OpenMP scaling
TT = [1, 2, 4, 6, 8, 10]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
t5 = []
for ax, (g, name) in zip(axs, GRAPHS):
    base = med(sel(adapt, g=g, version="S1", phase="phase3", topk=0).query("`lambda`==0.005").t_total)
    for v, col, mk, ls, ph, lab in [("P1", C2, "s", "-", "phase3", "P1 lock (paper design)"),
                                    ("P2", C1, "o", "-", "phase3", "P2 async frames (ours)"),
                                    ("P2-barrier", GREY, "^", ":", "phase3_barrier", "P2 first design (barrier)")]:
        ys = [base / med(sel(adapt, g=g, version=v, phase=ph, topk=0).query(f"`lambda`==0.005 and threads=={T}").t_total)
              for T in TT]
        ax.plot(TT, ys, marker=mk, color=col, ls=ls, label=lab)
    ax.plot(TT, TT, color=LIGHT, lw=1, ls="--", label="ideal")
    ax.axvspan(6, 10.4, color="#f3f3f3", zorder=0)
    ax.set_title(name, loc="left")
    ax.set_xticks(TT)
    ax.set_xlabel("threads")
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(0, 10.5)
axs[0].set_ylabel("speedup over S1")
axs[0].text(6.2, 9.6, "efficiency\ncores", fontsize=6.5, color="#666666", va="top")
axs[2].legend(loc="upper left", fontsize=6.5)
save(fig, "f3_openmp_scaling")
for g, name in GRAPHS:
    base = med(sel(adapt, g=g, version="S1", phase="phase3", topk=0).query("`lambda`==0.005").t_total)
    row = {"Graph": SHORT[g], "S1 (s)": fmt_t(base)}
    for v in ["P1", "P2"]:
        for T in [1, 4, 6, 10]:
            t = med(sel(adapt, g=g, version=v, phase="phase3", topk=0).query(f"`lambda`==0.005 and threads=={T}").t_total)
            row[f"{v} T={T}"] = f"{base/t:.2f}"
    t5.append(row)
tex_table(pd.DataFrame(t5), "t5_openmp_scaling",
          "Shared-memory speedup over S1 on the Mac (10 cores: 6 performance + 4 efficiency), absolute mode, "
          "$\\lambda=0.005$; medians of 5 runs.", "tab:omp", "lr" + "r" * 8)

# ============================================================================= F4 lock cost by mode
fig, ax = plt.subplots(figsize=(3.4, 2.1))
modes = [("abs", 0, 0.005, "absolute $\\lambda$=0.005"), ("k10", 10, 0.005, "top-10"), ("k100", 100, 0.005, "top-100")]
t4 = []
for i, (g, name) in enumerate(GRAPHS):
    for j, (m, k, lam, lab) in enumerate(modes):
        q = f"`lambda`=={lam} and threads==10"
        p1 = med(sel(adapt, g=g, version="P1", phase="phase3", topk=k).query(q).t_total)
        p2 = med(sel(adapt, g=g, version="P2", phase="phase3", topk=k).query(q).t_total)
        ax.bar(i + (j - 1) * 0.26, p1 / p2, 0.24, color=[C1, C2, C3][j], edgecolor="white", linewidth=0.5,
               hatch=["", "///", ".."][j], label=lab if i == 0 else None)
        ax.text(i + (j - 1) * 0.26, p1 / p2 + 0.02, f"{p1/p2:.2f}", ha="center", fontsize=6)
        t4.append({"Graph": SHORT[g], "mode": lab, "P1 (s)": fmt_t(p1), "P2 (s)": fmt_t(p2), "P1/P2": f"{p1/p2:.2f}"})
ax.axhline(1, color=DARK, lw=0.8)
ax.set_xticks(range(3), [SHORT[g] for g, _ in GRAPHS])
ax.set_ylabel("P1 time / P2 time")
ax.set_ylim(0.6, 1.75)
ax.set_title("Removing the lock, 10 threads (>1: P2 faster)", loc="left")
ax.legend(loc="upper left", fontsize=6.5, ncol=3)
save(fig, "f4_lock_vs_mode")
tex_table(pd.DataFrame(t4), "t4_lock_vs_mode", "P1 (shared array under one lock) against P2 (private frames, "
          "asynchronous epochs) at 10 threads, by stopping mode; medians of 5 (absolute) or 5 (top-$k$) runs.",
          "tab:lock", "llrrr")
for r in t4:
    F.append(f"Lock removal {r['Graph']} {r['mode']}: P1 {r['P1 (s)']}s vs P2 {r['P2 (s)']}s -> {r['P1/P2']}x")

# ============================================================================= MPI (Phase 4)
h = adapt[(adapt.phase == "phase4") & adapt.version.str.startswith("H")].copy()
h3n = h[h.procs == 3]
DEFAULT_EP = {g: int(sel(h3n, g=g, version="H3", protocol="ibarrier", topk=0).query("`lambda`==0.005").epoch.min())
              for g, _ in GRAPHS}


def h_t(g, v, proto="ibarrier", ep=None, k=0, lam=0.005, col="t_total"):
    ep = ep or DEFAULT_EP[g]
    r = sel(h3n, g=g, version=v, protocol=proto, topk=k)
    r = r[(r["lambda"] == lam) & (r.epoch == ep)]
    return med(r[col]), r


# --- F5 versions on 3 machines vs single machine
fig, ax = plt.subplots(figsize=(3.4, 2.3))
t6 = []
for i, (g, name) in enumerate(GRAPHS):
    s1 = med(sel(adapt, g=g, version="S1", phase="phase4", topk=0).query("`lambda`==0.005").t_total)
    p2 = med(sel(adapt, g=g, version="P2", phase="phase3", topk=0).query("`lambda`==0.005 and threads==10").t_total)
    vals = []
    for j, v in enumerate(["H1", "H2", "H3"]):
        t, r = h_t(g, v)
        vals.append(t)
        ax.bar(i + (j - 1) * 0.26, t, 0.24, color=[C2, C3, C1][j], edgecolor="white", linewidth=0.5,
               hatch=["///", "..", ""][j], label=["H1 baseline (IPDPS-style)", "H2 + small check (C2)",
                                                   "H3 + rate split (C3)"][j] if i == 0 else None)
        t6.append({"Graph": SHORT[g], "version": v, "time (s)": fmt_t(t),
                   "bytes/check": f"{int(r.bytes_per_check.iloc[0]):,}",
                   "comm (s)": fmt_t(med(r.t_comm)), "speedup vs S1": f"{s1/t:.2f}",
                   "vs H1": f"{vals[0]/t:.2f}"})
    ax.plot([i - 0.4, i + 0.4], [p2, p2], color=DARK, lw=1, ls="--", label="P2, Mac alone (10 threads)" if i == 0 else None)
    F.append(f"{SHORT[g]} 3 machines: H1 {vals[0]:.2f}s, H2 {vals[1]:.2f}s, H3 {vals[2]:.2f}s; "
             f"H1/H3 = {vals[0]/vals[2]:.2f}x; Mac-alone P2 {p2:.3f}s; S1 {s1:.2f}s")
ax.set_yscale("log")
ax.set_xticks(range(3), [SHORT[g] for g, _ in GRAPHS])
ax.set_ylabel("time (s, log scale)")
ax.set_title("3 machines (10+4+4 threads), ibarrier", loc="left")
ax.legend(fontsize=6.3, loc="upper left")
ax.set_ylim(0.03, 200)
save(fig, "f5_mpi_versions")
tex_table(pd.DataFrame(t6), "t6_mpi_versions",
          "Hybrid MPI+OpenMP on three machines (Mac 10 + Surface 4 + EliteBook 4 threads, phone hotspot), "
          "protocol Ibarrier+Reduce, default epoch, $\\lambda=0.005$; medians of 10 runs (5 for H2).",
          "tab:mpi", "llrrrrr")

# --- F6 communication volume and time share
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0))
for i, (g, name) in enumerate(GRAPHS):
    for j, v in enumerate(["H1", "H3"]):
        t, r = h_t(g, v)
        b = r.bytes_per_check.iloc[0]
        axs[0].bar(i + (j - 0.5) * 0.36, b / 1024, 0.34, color=[C2, C1][j], hatch=["///", ""][j],
                   edgecolor="white", label=["H1: full count vector", "H2/H3: tracked counts only"][j] if i == 0 else None)
        axs[0].text(i + (j - 0.5) * 0.36, b / 1024 * 1.15, f"{b/1024:,.0f}", ha="center", fontsize=6)
        c = med(r.t_comm)
        axs[1].bar(i + (j - 0.5) * 0.36, c / t * 100, 0.34, color=[C2, C1][j], hatch=["///", ""][j], edgecolor="white")
    hb = h_t(g, "H1")[1].bytes_per_check.iloc[0]
    h3b = h_t(g, "H3")[1].bytes_per_check.iloc[0]
    F.append(f"{SHORT[g]} message per check: H1 {hb/1024:.0f} KiB vs H3 {h3b/1024:.1f} KiB ({hb/h3b:.0f}x smaller)")
axs[0].set_yscale("log")
axs[0].set_ylabel("KiB per check (log)")
axs[0].set_title("Message size per stopping check", loc="left")
axs[1].set_ylabel("% of run time in MPI")
axs[1].set_title("Share of time spent communicating", loc="left")
for ax in axs:
    ax.set_xticks(range(3), [SHORT[g] for g, _ in GRAPHS])
axs[0].legend(fontsize=6.5, loc="upper left")
axs[1].set_ylim(0, 100)
save(fig, "f6_communication")

# --- F7 protocols
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=False)
t7 = []
protos = ["allreduce", "iallreduce", "ibarrier"]
for ax, (g, name) in zip(axs, GRAPHS):
    for j, v in enumerate(["H1", "H3"]):
        ys = [h_t(g, v, proto=p)[0] for p in protos]
        ax.bar(np.arange(3) + (j - 0.5) * 0.36, ys, 0.34, color=[C2, C1][j], hatch=["///", ""][j],
               edgecolor="white", label=["H1 (full vector)", "H3 (tracked + rate split)"][j])
        for p, y in zip(protos, ys):
            t7.append({"Graph": SHORT[g], "version": v, "protocol": p, "time (s)": fmt_t(y)})
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["Allreduce", "Iallreduce", "Ibarrier\n+Reduce"])
    ax.set_title(name, loc="left")
axs[0].set_ylabel("time (s, log scale)")
axs[2].legend(fontsize=6.5, loc="upper right")
save(fig, "f7_protocols")
tp = pd.DataFrame(t7).pivot_table(index=["Graph", "version"], columns="protocol", values="time (s)", aggfunc="first").reset_index()
tp.columns.name = None
tex_table(tp[["Graph", "version"] + protos], "t7_protocols",
          "Collective protocol for the stopping check (C4), three machines, $\\lambda=0.005$; median time in seconds.",
          "tab:protocols", "llrrr")
for g, _ in GRAPHS:
    for v in ["H1", "H3"]:
        ys = {p: h_t(g, v, proto=p)[0] for p in protos}
        best = min(ys, key=ys.get)
        F.append(f"Protocols {SHORT[g]} {v}: " + ", ".join(f"{p} {ys[p]:.2f}s" for p in protos) + f" -> best {best}")

# --- F8 check frequency
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=False)
t8 = []
for ax, (g, name) in zip(axs, GRAPHS):
    eps = [DEFAULT_EP[g], 1000, 4000, 16000]
    for j, v in enumerate(["H1", "H3"]):
        ys = [h_t(g, v, ep=e)[0] for e in eps]
        tau = [med(h_t(g, v, ep=e)[1].tau / h_t(g, v, ep=e)[1].omega) for e in eps]
        ax.plot(eps, ys, marker=["s", "o"][j], color=[C2, C1][j], label=["H1", "H3"][j])
        for e, y, tw in zip(eps, ys, tau):
            t8.append({"Graph": SHORT[g], "version": v, "samples/epoch": e, "time (s)": fmt_t(y), "tau/omega": f"{tw:.2f}"})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("samples per epoch (log)")
    ax.set_title(name, loc="left")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
axs[0].set_ylabel("time (s, log scale)")
axs[0].legend(fontsize=6.5, loc="lower left")
save(fig, "f8_check_frequency")
tex_table(pd.DataFrame(t8), "t8_check_frequency", "Effect of the check frequency (samples per epoch), three "
          "machines, Ibarrier+Reduce; $\\tau/\\omega$ shows the cost of checking less often (overshoot).",
          "tab:freq", "llrrr")

# --- F9 work split
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
hosts = ["lima-ubuntu", "Surface", "Hp-Elitebook"]
hlab = {"lima-ubuntu": "Mac (10T)", "Surface": "Surface (4T)", "Hp-Elitebook": "EliteBook (4T)"}
t9 = []
for ax, (g, name) in zip(axs, GRAPHS):
    for j, v in enumerate(["H2", "H3"]):
        r = h_t(g, v)[1]
        shares = np.zeros(3)
        for s in r.node_samples:
            info = {hh: smp for hh, _, smp in node_info(s)}
            tot = sum(info.values())
            shares += np.array([info.get(hh, 0) / tot for hh in hosts])
        shares /= len(r)
        left = 0
        for k, hh in enumerate(hosts):
            ax.barh(j, shares[k], left=left, color=[C1, C2, C3][k], edgecolor="white", linewidth=1,
                    hatch=["", "///", ".."][k], label=hlab[hh] if (j == 0 and ax is axs[0]) else None)
            if shares[k] > 0.15:
                ax.text(left + shares[k] / 2, j, f"{shares[k]*100:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if k == 0 else DARK)
            left += shares[k]
        t9.append({"Graph": SHORT[g], "version": v, **{hlab[hh]: f"{shares[k]*100:.0f}\\%" for k, hh in enumerate(hosts)},
                   "time (s)": fmt_t(h_t(g, v)[0])})
    ax.set_yticks([0, 1], ["H2: equal\nepoch quota", "H3: quota\nby pilot rate"])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_title(name, loc="left")
    ax.grid(False)
axs[0].legend(fontsize=6.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.15))
save(fig, "f9_work_split")
fig.suptitle("Realised share of all samples drawn by each machine", x=0.01, ha="left", y=1.18, fontsize=9)
tex_table(pd.DataFrame(t9), "t9_work_split", "Realised share of samples drawn by each machine with equal per-epoch "
          "quotas (H2) and quotas proportional to the pilot sampling rate (H3). Nodes sample continuously, so the "
          "realised split follows machine speed in both cases; the quota changes how often each node reports.",
          "tab:split", "llrrrr")

# ============================================================================= F11 node scaling (phase 4b)
nb = adapt[(adapt.phase == "phase4b") & adapt.version.str.startswith("H")].copy()
SETUPS = [("lima-ubuntu", "Mac"), ("Surface+lima-ubuntu", "Mac+\nSurface"), ("Hp-Elitebook+lima-ubuntu", "Mac+\nHP"),
          ("Hp-Elitebook+Surface+lima-ubuntu", "all 3")]
nb["setup"] = nb.node_samples.map(lambda s: "+".join(sorted(h for h, _, _ in node_info(s))))
t13 = []
if len(nb):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, (g, name) in zip(axs, GRAPHS):
        p2 = med(sel(adapt, g=g, version="P2", phase="phase3", topk=0).query("`lambda`==0.005 and threads==10").t_total)
        for j, v in enumerate(["H1", "H2", "H3"]):
            ys = [med(nb[(nb.g == g) & (nb.version == v) & (nb.setup == k)].t_total) for k, _ in SETUPS]
            ax.plot(range(4), ys, marker=["s", "^", "o"][j], color=[C2, C3, C1][j],
                    label=["H1 baseline", "H2 (+C2)", "H3 (+C2+C3)"][j])
        ax.axhline(p2, color=DARK, lw=0.8, ls="--")
        ax.text(3.05, p2, "P2, Mac", fontsize=6, va="bottom", ha="right")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if round(v, 3) in (0.2, 0.3, 0.4, 0.5, 0.6, 2, 3, 5, 20, 30) else ""))
        ax.set_xticks(range(4), [l for _, l in SETUPS])
        ax.set_title(name, loc="left")
    axs[0].set_ylabel("time (s, log scale)")
    axs[0].legend(fontsize=6.5, loc="upper left")
    save(fig, "f11_node_scaling")
    for g, name in GRAPHS:
        for v in ["H1", "H2", "H3"]:
            row = {"Graph": SHORT[g], "version": v}
            base = med(nb[(nb.g == g) & (nb.version == v) & (nb.setup == "lima-ubuntu")].t_total)
            for k, lab in SETUPS:
                r = nb[(nb.g == g) & (nb.version == v) & (nb.setup == k)]
                row[lab.replace("\n", "")] = fmt_t(med(r.t_total))
            t13.append(row)
            all3 = med(nb[(nb.g == g) & (nb.version == v) & (nb.setup == SETUPS[3][0])].t_total)
            F.append(f"Node scaling {SHORT[g]} {v} (bind-to none, Wi-Fi): Mac alone {base:.3f}s -> all 3 machines "
                     f"{all3:.3f}s ({all3/base:.2f}x slower)")
    tex_table(pd.DataFrame(t13), "t13_node_scaling",
              "Scaling across machines with every node using all its cores (\\texttt{--bind-to none}): median time "
              "in seconds, Ibarrier+Reduce, default epoch, $\\lambda=0.005$, 5 seeds (one run of H3 on Facebook with "
              "all three machines was lost to a Wi-Fi drop, so that cell is a median of 4).", "tab:nodes", "llrrrr")
    F.append(f"Phase 4b: {len(nb)} of 180 scaling runs completed; "
             f"{int(nb.c_within_lambda.sum())}/{len(nb)} within lambda.")

# ============================================================================= baseline per core / per node
PAPER = {  # Borassi & Natale (ESA 2016, arXiv:1604.08553), lambda=0.005, delta=0.1, 48-core Xeon E7-8857 v2 3.0 GHz
    "soc-Epinions1": {"samples": 58223, "time": 0.671, "edges": 671.9},
    "com-amazon": {"samples": 40711, "time": 0.340, "edges": 21.9},
}
t10 = []
for g, name in GRAPHS:
    s1 = sel(adapt, g=g, version="S1", phase="phase3", topk=0)
    s1 = s1[s1["lambda"] == 0.005]
    ours_sps = med(s1.samples / s1.t_total)
    ours_eps = med(s1.edges_visited / s1.t_total)
    ours_epsamp = med(s1.edges_per_sample)
    p2 = sel(adapt, g=g, version="P2", phase="phase3", topk=0)
    p2 = p2[(p2["lambda"] == 0.005) & (p2.threads == 10)]
    node_sps = med(p2.samples / p2.t_total)
    t3n, r3 = h_t(g, "H3")
    clus_sps = med(r3.tau / r3.t_total)
    row = {"Graph": SHORT[g]}
    if g in PAPER:
        P = PAPER[g]
        row.update({"paper samples": f"{P['samples']:,}", "paper time (s)": f"{P['time']:.3f}",
                    "paper edges/sample": f"{P['edges']:.1f}",
                    "paper samples/s/core$^*$": f"{P['samples']/P['time']:,.0f}"})
    else:
        row.update({"paper samples": "n/a", "paper time (s)": "n/a", "paper edges/sample": "n/a",
                    "paper samples/s/core$^*$": "n/a"})
    row.update({"ours samples": f"{med(s1.samples):,.0f}", "ours edges/sample": f"{ours_epsamp:,.0f}",
                "ours samples/s/core": f"{ours_sps:,.0f}", "ours samples/s/node (10T)": f"{node_sps:,.0f}",
                "ours samples/s, 3 nodes": f"{clus_sps:,.0f}"})
    t10.append(row)
    if g in PAPER:
        F.append(f"Baseline {SHORT[g]}: paper {PAPER[g]['samples']} samples / {PAPER[g]['time']}s / "
                 f"{PAPER[g]['edges']} edges per sample ({PAPER[g]['samples']/PAPER[g]['time']:.0f} samples/s, single core assumed); "
                 f"ours S1 {med(s1.samples):.0f} samples, {ours_epsamp:.0f} edges/sample, {ours_sps:.0f} samples/s/core, "
                 f"{ours_eps/1e6:.0f} M edges/s/core; per node (P2 10T) {node_sps:.0f} samples/s")
    else:
        F.append(f"Baseline {SHORT[g]} (not in paper): ours S1 {ours_sps:.0f} samples/s/core, {ours_epsamp:.0f} edges/sample, "
                 f"per node {node_sps:.0f} samples/s")
tb = pd.DataFrame(t10)
tex_table(tb[["Graph", "paper samples", "paper time (s)", "paper edges/sample", "paper samples/s/core$^*$",
              "ours samples", "ours edges/sample", "ours samples/s/core", "ours samples/s/node (10T)"]],
          "t10_baseline", "Per-core and per-node comparison with the results reported by Borassi and Natale "
          "($\\lambda=0.005$, $\\delta=0.1$). Paper: 48-core Xeon E7-8857 v2 at 3.0\\,GHz; ours: one M2 Pro core (S1) "
          "and the full Mac node (P2, 10 threads).", "tab:baseline", "l" + "r" * 8,
          notes="$^*$ The paper does not state the thread count; per-core figures assume its reported time is "
                "single-threaded. ego-Facebook is not evaluated in the paper and was added at the instructor's "
                "suggestion. The paper's com-amazon.all visits 21.9 edges per sample against ~15{,}500 on the SNAP "
                "com-Amazon graph used here, so that row is not directly comparable.")

# per-machine single core (facebook benchmark, phase "facebook")
fb = adapt[(adapt.phase == "facebook") & (adapt.version == "S1") & (adapt["lambda"] == 0.005) & (adapt.topk == 0)]
tm = []
for hh, lab in [("lima-ubuntu", "MacBook M2 Pro (Lima VM)"), ("Surface", "Surface Laptop 3 (WSL)"),
                ("Hp-Elitebook", "HP EliteBook 840 G3 (WSL)")]:
    r = fb[fb.host == hh]
    s0 = df[(df.phase == "facebook") & (df.version == "S0") & (df.host == hh)]
    tm.append({"Machine": lab, "S1 samples/s (1 core)": f"{med(r.samples_per_s):,.0f}",
               "rel.\\ to Mac": f"{med(r.samples_per_s)/med(fb[fb.host=='lima-ubuntu'].samples_per_s):.2f}",
               "Brandes 1T (s)": fmt_t(med(s0[s0.threads == 1].t_total)),
               "Brandes all cores (s)": fmt_t(med(s0[s0.threads > 1].t_total))})
tex_table(pd.DataFrame(tm), "t11_machines", "Single-core sampling rate and exact Brandes time of each machine "
          "on ego-Facebook ($\\lambda=0.005$, medians of 5 runs).", "tab:machines", "lrrrr")

fig, ax = plt.subplots(figsize=(3.4, 2.1))
xs = np.arange(2)
for j, (lab, vals, col, hat) in enumerate([
        ("paper (1 core assumed)", [PAPER[g]["samples"] / PAPER[g]["time"] for g in ["soc-Epinions1", "com-amazon"]], GREY, "///"),
        ("ours S1, 1 M2 core", [med(sel(adapt, g=g, version="S1", phase="phase3", topk=0).query("`lambda`==0.005").pipe(lambda d: d.samples / d.t_total))
                                for g in ["soc-Epinions1", "com-amazon"]], C1, ""),
        ("ours P2, Mac node", [med(sel(adapt, g=g, version="P2", phase="phase3", topk=0).query("`lambda`==0.005 and threads==10").pipe(lambda d: d.samples / d.t_total))
                               for g in ["soc-Epinions1", "com-amazon"]], C3, "..")]):
    ax.bar(xs + (j - 1) * 0.26, vals, 0.24, color=col, hatch=hat, edgecolor="white", label=lab)
ax.set_yscale("log")
ax.set_xticks(xs, ["Epinions", "Amazon$^\\dagger$"])
ax.set_ylabel("samples per second (log)")
ax.set_title("Sampling throughput vs the paper ($\\lambda$=0.005)", loc="left")
ax.legend(fontsize=6.5, loc="upper right")
ax.text(1.0, 1.5e3, "$^\\dagger$different graph version\n(21.9 vs 15.5k edges/sample)", fontsize=6, ha="center")
ax.set_ylim(1e3, 5e6)
save(fig, "f10_baseline_throughput")

# ============================================================================= best configuration
best = []
for g, name in GRAPHS:
    cand = adapt[(adapt.g == g) & (adapt.topk == 0) & (adapt["lambda"] == 0.005) & ~adapt.one_thread_per_proc
                 & adapt.phase.isin(["phase3", "phase4", "phase4b"])]
    cand = cand.copy()
    cand["cfg"] = cand.apply(lambda r: (f"{r.version}" + (f", {int(r.threads)}T" if r.version in ("P1", "P2", "P2-barrier") else "")
                                         + (f", {r.protocol}, {r.split}, ep={int(r.epoch)}" if str(r.version).startswith("H") else "")
                                         + f" [{r.phase}]"), axis=1)
    grp = cand.groupby("cfg").t_total.agg(["median", "count"]).reset_index().sort_values("median")
    grp = grp[grp["count"] >= 3]
    s1 = med(sel(adapt, g=g, version="S1", phase="phase3", topk=0).query("`lambda`==0.005").t_total)
    p1_10 = med(sel(adapt, g=g, version="P1", phase="phase3", topk=0).query("`lambda`==0.005 and threads==10").t_total)
    h1 = h_t(g, "H1")[0]
    top = grp.iloc[0]
    best.append({"Graph": SHORT[g], "best configuration": top.cfg.split(" [")[0], "time (s)": fmt_t(top["median"]),
                 "vs S1": f"{s1/top['median']:.2f}$\\times$", "vs P1 (10T)": f"{p1_10/top['median']:.2f}$\\times$",
                 "vs H1 (3 nodes)": f"{h1/top['median']:.2f}$\\times$"})
    grp.head(8).to_csv(os.path.join(TAB, f"ranking_{SHORT[g].lower()}.csv"), index=False)
    F.append(f"Best configuration {SHORT[g]}: {top.cfg} at {top['median']:.3f}s (S1 {s1:.2f}s, P1-10T {p1_10:.3f}s, H1 {h1:.2f}s)")
tex_table(pd.DataFrame(best), "t12_best", "Fastest configuration per graph (absolute mode, $\\lambda=0.005$, "
          "median of $\\geq 3$ runs) and its speedup over the sequential reference S1, the paper's lock design P1, and "
          "the IPDPS-style distributed baseline H1.", "tab:best", "llrrrr")

# ============================================================================= findings
with open(os.path.join(OUT, "findings.md"), "w") as f:
    f.write("# Phase 5 findings (generated by scripts/phase5_analysis.py)\n\n")
    f.write(f"Runs parsed: {len(df)} RESULT lines ({len(adapt)} adaptive runs).\n\n")
    for line in F:
        f.write(f"- {line}\n")
    f.write("\nNote: the 1-2 machine scaling runs in results/phase4 used one thread per node and are superseded by "
            "results/phase4_scaling (rerun with --bind-to none on router Wi-Fi).")
    f.write("\nNote: Phase 4 runs with 1-2 MPI processes were pinned to one core by Open MPI's default binding "
            "(\"bind to core\" when np <= 2); they are excluded from the best-configuration ranking and the "
            "single-machine reference uses P2 with 10 threads.\n")
print(open(os.path.join(OUT, "findings.md")).read())
print("figures:", sorted(os.listdir(FIG)))
print("tables:", sorted(os.listdir(TAB)))
