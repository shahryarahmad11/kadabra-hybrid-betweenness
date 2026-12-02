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
            elif d.get("version", "").endswith("-det"):
                last = None                      # deterministic checks are reported separately
            else:
                rows.append(d); last = d
        elif line.startswith("COMPARE") and last is not None:
            last.update({"c_" + k: v for k, v in kv(line).items()}); last = None

def gname(d): return os.path.basename(d["graph"]).split(".")[0]
cols = ["host", "graph", "directed", "n", "arcs", "version", "procs", "nodes", "threads", "protocol", "split", "epoch",
        "lambda", "topk", "seed", "vd", "omega",
        "tau", "early", "t_total", "t_sample", "t_check", "samples_per_s",
        "checks", "full_checks", "bytes_per_check", "bytes_sent_per_node", "t_bcast", "t_comm",
        "node_samples", "c_max_abs_err", "c_mean_abs_err", "c_within_lambda", "c_topk_overlap"]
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
    d.setdefault("threads", "1")
    cfg = d.get("nodes", d["host"])
    if "protocol" in d:
        cfg += f" {d['protocol']} {d['split']} ep={d['epoch']}"
    groups.setdefault((d["host"], gname(d), d["version"], int(d["threads"]), cfg, d["lambda"], d["topk"]), []).append(d)
s1 = {}
for (h, g, v, T, cfg, l, k), ds in groups.items():
    if v == "S1": s1[(h, g, l, k)] = st.median(float(x["t_total"]) for x in ds)
print(f"\n{'graph':<19} {'ver':<4} {'T':<3} {'lambda':<7} {'k':<4} {'runs':<5} {'tau/om':<7} "
      f"{'t_total':<9} {'speedup':<8} {'samples/s':<10} {'max_err':<9} {'within':<7} {'B/check':<8} {'t_comm':<7} config")
med_rows = []
for (h, g, v, T, cfg, l, k), ds in sorted(groups.items()):
    m = lambda key: st.median(float(x[key]) for x in ds)
    errs = [float(x.get("c_max_abs_err", "nan")) for x in ds]
    within = sum(int(x.get("c_within_lambda", 0)) for x in ds)
    ovl = [x.get("c_topk_overlap", "") for x in ds]
    base = s1.get((h, g, l, k))
    spd = round(base / m("t_total"), 2) if base else ""
    bpc = ds[0].get("bytes_per_check", "")
    tcomm = round(m("t_comm"), 3) if "t_comm" in ds[0] else ""
    r = dict(host=h, graph=g, version=v, threads=T, config=cfg, **{"lambda": l}, topk=k, runs=len(ds),
             speedup_vs_S1=spd, bytes_per_check=bpc, t_comm=tcomm,
             tau_over_omega=round(m("tau") / m("omega"), 3), t_total=round(m("t_total"), 4),
             samples_per_s=round(m("samples_per_s")), max_err=max(errs),
             within=f"{within}/{len(ds)}" if k == "0" else "", topk_overlap=" ".join(ovl))
    med_rows.append(r)
    print(f"{g[:19]:<19} {v:<4} {T:<3} {l:<7} {k:<4} {len(ds):<5} {r['tau_over_omega']:<7} {r['t_total']:<9} "
          f"{str(spd):<8} {r['samples_per_s']:<10} {r['max_err']:<9.2e} {r['within']:<7} {str(bpc):<8} {str(tcomm):<7} {cfg}")
if out and med_rows:
    with open(os.path.splitext(out)[0] + "_medians.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(med_rows[0].keys())); w.writeheader(); w.writerows(med_rows)
