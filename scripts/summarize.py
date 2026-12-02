#!/usr/bin/env python3
"""Parse RESULT/COMPARE lines into a CSV (one row per run) and print medians per configuration.
A configuration is (host, graph, version, threads, lambda, topk). Speedup is against the
median S1 run on the same host, graph, lambda and topk:
  speedup   = S1 t_total / t_total   (time to solution; tau varies from run to run)
  rate_up   = samples_per_s / S1 samples_per_s   (sampling throughput; not affected by tau)
usage: summarize.py file1.txt [file2.txt ...] [--out summary.csv]"""
import sys, os, csv, statistics as st

def kv(line):
    return dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)

args = sys.argv[1:]; out = None
if "--out" in args:
    i = args.index("--out"); out = args[i + 1]; args = args[:i] + args[i + 2:]

rows, brandes = [], []
for path in args:
    host = os.path.basename(path).rsplit("_", 1)[-1].replace(".txt", "")
    last = None
    for line in open(path):
        if line.startswith("RESULT"):
            d = kv(line); d["host"] = host
            if d.get("version") == "S0":
                brandes.append(d); last = None
            else:
                rows.append(d); last = d
        elif line.startswith("COMPARE") and last is not None:
            last.update({"c_" + k: v for k, v in kv(line).items()}); last = None

def gname(d): return os.path.basename(d["graph"]).split(".")[0]
for d in rows:                      # Phase 1 files have no threads field
    d.setdefault("threads", "1"); d.setdefault("version", "S1")
cols = ["host", "graph", "directed", "n", "arcs", "version", "threads", "lambda", "topk", "seed", "vd",
        "omega", "tau", "drawn", "early", "checks", "t_total", "t_pilot", "t_sample", "t_check",
        "t_lock", "t_merge", "samples_per_s",
        "c_max_abs_err", "c_mean_abs_err", "c_within_lambda", "c_topk_overlap"]
if out:
    base = os.path.splitext(out)[0]
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for d in rows: w.writerow([gname(d) if c == "graph" else d.get(c, "") for c in cols])
    with open(base + "_brandes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["host", "graph", "n", "arcs", "threads", "t_total"])
        for d in brandes: w.writerow([d["host"], gname(d), d["n"], d["arcs"], d["threads"], d["t_total"]])

print("Exact Brandes")
for d in brandes:
    print(f"  {d['host']:<14} {gname(d):<22} threads={d['threads']:<3} t={float(d['t_total']):.2f}s")
groups = {}
for d in rows:
    groups.setdefault((d["host"], gname(d), d["version"], int(d["threads"]), d["lambda"], d["topk"]), []).append(d)

def med(ds, key):
    vals = [float(x[key]) for x in ds if x.get(key, "") != ""]
    return st.median(vals) if vals else float("nan")

base = {}                          # S1 reference per (host, graph, lambda, topk)
for (h, g, v, t, l, k), ds in groups.items():
    if v == "S1": base[(h, g, l, k)] = (med(ds, "t_total"), med(ds, "samples_per_s"))

print(f"\n{'host':<13} {'graph':<18} {'ver':<4} {'T':>3} {'lambda':<7} {'k':<4} {'runs':<4} "
      f"{'tau/om':<7} {'t_total':<8} {'speedup':<8} {'rate_up':<8} {'eff':<6} {'lock%':<6} "
      f"{'checks':<7} {'max_err':<9} {'within':<6} topk_ovl")
med_rows = []
for key in sorted(groups, key=lambda x: (x[0], x[1], float(x[4]), int(x[5]), x[2] != "S1", x[2], x[3])):
    h, g, v, t, l, k = key; ds = groups[key]
    errs = [float(x["c_max_abs_err"]) for x in ds if x.get("c_max_abs_err")]
    within = sum(int(x.get("c_within_lambda", 0) or 0) for x in ds)
    ovl = [x.get("c_topk_overlap", "") for x in ds]
    tt, rate = med(ds, "t_total"), med(ds, "samples_per_s")
    bt, brate = base.get((h, g, l, k), (float("nan"), float("nan")))
    sp, ru = bt / tt, rate / brate
    lock = 100.0 * med(ds, "t_lock") / med(ds, "t_sample") if v == "P1" else float("nan")
    r = dict(host=h, graph=g, version=v, threads=t, **{"lambda": l}, topk=k, runs=len(ds),
             tau_over_omega=round(med(ds, "tau") / med(ds, "omega"), 3), t_total=round(tt, 4),
             speedup=round(sp, 3), rate_up=round(ru, 3), efficiency=round(ru / t, 3),
             lock_pct=round(lock, 1), checks=med(ds, "checks"),
             samples_per_s=round(rate), max_err=max(errs) if errs else "",
             within=f"{within}/{len(ds)}" if k == "0" and errs else "", topk_overlap=" ".join(ovl))
    med_rows.append(r)
    me = f"{r['max_err']:.2e}" if errs else "-"
    lk = f"{lock:.1f}" if v == "P1" else "-"
    ck = f"{r['checks']:.0f}" if r['checks'] == r['checks'] else "-"
    print(f"{h:<13} {g:<18} {v:<4} {t:>3} {l:<7} {k:<4} {len(ds):<4} {r['tau_over_omega']:<7} "
          f"{tt:<8.4f} {sp:<8.2f} {ru:<8.2f} {ru / t:<6.2f} {lk:<6} {ck:<7} {me:<9} "
          f"{r['within']:<6} {r['topk_overlap']}")
if out and med_rows:
    with open(os.path.splitext(out)[0] + "_medians.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(med_rows[0].keys())); w.writeheader(); w.writerows(med_rows)
