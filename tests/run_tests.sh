#!/bin/bash
# Correctness tests: exact Brandes on hand-checked graphs, then KADABRA vs Brandes.
cd "$(dirname "$0")/.." || exit 1
fail=0; tmp=$(mktemp -d)

echo "== 1. Brandes on hand-checked graphs =="
while read -r file dir v want; do
    [[ "$file" =~ ^# ]] && continue
    flag=""; [ "$dir" = 1 ] && flag="-d"
    ./bin/brandes -g tests/$file $flag -o $tmp/ex.txt > /dev/null
    got=$(awk -v v="$v" '$1==v {print $2}' $tmp/ex.txt)
    ok=$(awk -v a="$got" -v b="$want" 'BEGIN{d=a-b; if(d<0)d=-d; print (d<1e-6)?1:0}')
    if [ "$ok" = 1 ]; then echo "  ok   $file v=$v bc=$got"; else echo "  FAIL $file v=$v got=$got want=$want"; fail=1; fi
done < tests/expected.txt

echo "== 2. KADABRA (lambda=0.01) on the same graphs =="
for f in path5 star5 square bridge; do
    ./bin/brandes -g tests/$f.txt -o $tmp/ex.txt > /dev/null
    ./bin/kadabra_seq -g tests/$f.txt -l 0.01 -o $tmp/ap.txt > /dev/null
    r=$(python3 scripts/compare.py $tmp/ex.txt $tmp/ap.txt --lambda 0.01)
    echo "  $f: $r"; [[ "$r" == *within_lambda=1* ]] || fail=1
done
./bin/brandes -g tests/dpath4.txt -d -o $tmp/ex.txt > /dev/null
./bin/kadabra_seq -g tests/dpath4.txt -d -l 0.01 -o $tmp/ap.txt > /dev/null
r=$(python3 scripts/compare.py $tmp/ex.txt $tmp/ap.txt --lambda 0.01)
echo "  dpath4 (directed): $r"; [[ "$r" == *within_lambda=1* ]] || fail=1

echo "== 3. Deterministic mode: S1, P1, P2 must give identical counts =="
for f in bridge square; do
    ./bin/kadabra_seq -g tests/$f.txt -N 5000 -s 9 -o $tmp/s1.txt > /dev/null
    for v in p1 p2; do for t in 1 3; do
        ./bin/kadabra_omp -v $v -t $t -g tests/$f.txt -N 5000 -s 9 -o $tmp/p.txt > /dev/null
        if cmp -s $tmp/s1.txt $tmp/p.txt; then echo "  ok   $f $v threads=$t identical"; else echo "  FAIL $f $v threads=$t differs"; fail=1; fi
    done; done
done
./bin/kadabra_seq -g tests/dpath4.txt -d -N 5000 -s 9 -o $tmp/s1.txt > /dev/null
./bin/kadabra_omp -v p2 -t 3 -g tests/dpath4.txt -d -N 5000 -s 9 -o $tmp/p.txt > /dev/null
if cmp -s $tmp/s1.txt $tmp/p.txt; then echo "  ok   dpath4 (directed) p2 identical"; else echo "  FAIL dpath4 p2 differs"; fail=1; fi

if command -v mpirun > /dev/null && [ -x bin/kadabra_mpi ]; then
    echo "== 4. MPI deterministic mode (2 local processes) must equal S1 =="
    ./bin/kadabra_seq -g tests/bridge.txt -N 5000 -s 9 -o $tmp/s1.txt > /dev/null
    for v in h1 h3; do
        mpirun --oversubscribe -np 2 ./bin/kadabra_mpi -v $v -t 1 -g tests/bridge.txt -N 5000 -s 9 -o $tmp/h.txt > /dev/null 2>&1 \
          || mpirun --oversubscribe --allow-run-as-root -np 2 ./bin/kadabra_mpi -v $v -t 1 -g tests/bridge.txt -N 5000 -s 9 -o $tmp/h.txt > /dev/null 2>&1
        if cmp -s $tmp/s1.txt $tmp/h.txt; then echo "  ok   bridge $v 2 processes identical"; else echo "  FAIL bridge $v differs"; fail=1; fi
    done
fi

rm -rf $tmp
[ $fail = 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
