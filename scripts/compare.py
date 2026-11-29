#!/usr/bin/env python3
"""Compare an approximate score file with the exact one (both "id score" per line).
usage: compare.py exact.txt approx.txt [--lambda L] [--topk K]"""
import argparse, sys

def load(p):
    d = {}
    with open(p) as f:
        for line in f:
            a = line.split()
            if len(a) >= 2: d[int(a[0])] = float(a[1])
    return d

ap = argparse.ArgumentParser()
ap.add_argument("exact"); ap.add_argument("approx")
ap.add_argument("--lambda", dest="lam", type=float, default=None)
ap.add_argument("--topk", type=int, default=0)
a = ap.parse_args()
ex, apx = load(a.exact), load(a.approx)
if set(ex) != set(apx):
    sys.exit("vertex sets differ")
errs = [abs(apx[v] - ex[v]) for v in ex]
mx = max(errs); mean = sum(errs) / len(errs)
line = f"COMPARE n={len(ex)} max_abs_err={mx:.3e} mean_abs_err={mean:.3e}"
if a.lam is not None:
    line += f" within_lambda={int(mx <= a.lam)}"
if a.topk:
    k = a.topk
    te = sorted(ex, key=lambda v: -ex[v])[:k]
    ta = sorted(apx, key=lambda v: -apx[v])[:k]
    line += f" topk={k} topk_overlap={len(set(te) & set(ta))}/{k}"
print(line)
