#!/usr/bin/env python3
"""Small synthetic test graphs (SNAP edge-list format), so the tests need no downloads.
usage: gen_graph.py ba   N M SEED  > out.txt   preferential attachment, power-law degrees
       gen_graph.py grid R C       > out.txt   R x C grid, high diameter (like a road network)
       gen_graph.py dba  N M SEED  > out.txt   directed preferential attachment"""
import random, sys

kind = sys.argv[1]
print(f"# synthetic {' '.join(sys.argv[1:])}")
if kind in ("ba", "dba"):
    n, m, seed = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rnd = random.Random(seed)
    targets = list(range(m))          # start from m isolated vertices
    pool = []
    for v in range(m, n):
        chosen = set()
        while len(chosen) < m:
            chosen.add(rnd.choice(pool) if pool and rnd.random() < 0.8 else rnd.choice(targets))
        for u in chosen:
            a, b = (v, u) if kind == "ba" or rnd.random() < 0.5 else (u, v)
            print(a, b)
            pool += [u, v]
        targets.append(v)
elif kind == "grid":
    r, c = int(sys.argv[2]), int(sys.argv[3])
    for i in range(r):
        for j in range(c):
            v = i * c + j
            if j + 1 < c: print(v, v + 1)
            if i + 1 < r: print(v, v + c)
else:
    sys.exit(__doc__)
