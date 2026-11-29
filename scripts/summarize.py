#!/usr/bin/env python3
"""Parse RESULT/COMPARE lines into a CSV (one row per run) and print medians per configuration.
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
cols = ["host", "graph", "directed", "n", "arcs", "version", "lambda", "topk", "seed", "vd", "omega",
        "tau", "early", "t_total", "t_sample", "t_check", "samples_per_s",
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
    groups.setdefault((d["host"], gname(d), d["lambda"], d["topk"]), []).append(d)
print(f"\n{'host':<14} {'graph':<22} {'lambda':<7} {'k':<4} {'runs':<5} {'tau/omega':<10} "
      f"{'t_total':<9} {'samples/s':<10} {'max_err':<9} {'within':<7} topk_ovl")
med_rows = []
for (h, g, l, k), ds in sorted(groups.items()):
    m = lambda key: st.median(float(x[key]) for x in ds)
    errs = [float(x.get("c_max_abs_err", "nan")) for x in ds]
    within = sum(int(x.get("c_within_lambda", 0)) for x in ds)
    ovl = [x.get("c_topk_overlap", "") for x in ds]
    r = dict(host=h, graph=g, **{"lambda": l}, topk=k, runs=len(ds),
             tau_over_omega=round(m("tau") / m("omega"), 3), t_total=round(m("t_total"), 4),
             samples_per_s=round(m("samples_per_s")), max_err=max(errs),
             within=f"{within}/{len(ds)}" if k == "0" else "", topk_overlap=" ".join(ovl))
    med_rows.append(r)
    print(f"{h:<14} {g:<22} {l:<7} {k:<4} {len(ds):<5} {r['tau_over_omega']:<10} {r['t_total']:<9} "
          f"{r['samples_per_s']:<10} {r['max_err']:<9.2e} {r['within']:<7} {r['topk_overlap']}")
if out and med_rows:
    with open(os.path.splitext(out)[0] + "_medians.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(med_rows[0].keys())); w.writeheader(); w.writerows(med_rows)
