#!/bin/bash
# Correctness tests for the OpenMP versions P1 and P2 (proposal Section 5.2).
#   T5  deterministic mode: P1 and P2 give exactly the same counts as S1, for any thread count
#   T6  conservation: every drawn sample is counted exactly once (tau = det_samples)
#   T8  (small) adaptive mode stays within lambda of exact Brandes, for every version
# Uses synthetic graphs from tests/gen_graph.py, so no datasets are needed.
cd "$(dirname "$0")/.." || exit 1
fail=0; tmp=$(mktemp -d)
MAXT=${MAXT:-$(nproc)}
THREADS=$(printf "%s\n" 1 2 3 $MAXT | sort -nu | tr "\n" " ")

python3 tests/gen_graph.py ba   3000 5 1 > $tmp/ba.txt
python3 tests/gen_graph.py grid 40 50    > $tmp/grid.txt
python3 tests/gen_graph.py dba  2000 4 2 > $tmp/dba.txt
GRAPHS="ba: grid: dba:-d"

echo "== T5/T6. deterministic mode: S1 = P1 = P2 for threads in {$THREADS} =="
for gd in $GRAPHS; do
    g=${gd%%:*}; fl=${gd#*:}
    for N in 1 257 20000; do
        ./bin/kadabra -v S1 -g $tmp/$g.txt $fl -D $N -s 11 -o $tmp/ref.txt > /dev/null
        bad=""
        for v in P1 P2; do
            for T in $THREADS; do
                for c in 0 3; do       # c=3: very short epochs, many frame switches
                    out=$(OMP_NUM_THREADS=$T ./bin/kadabra -v $v -g $tmp/$g.txt $fl -D $N -s 11 \
                          -c $c -o $tmp/x.txt)
                    tau=$(echo "$out" | grep -o " tau=[0-9]*" | cut -d= -f2)
                    cmp -s $tmp/ref.txt $tmp/x.txt || bad="$bad $v/T=$T/c=$c:counts"
                    [ "$tau" = "$N" ]              || bad="$bad $v/T=$T/c=$c:tau=$tau"
                done
            done
        done
        if [ -z "$bad" ]; then echo "  ok   $g N=$N"; else echo "  FAIL $g N=$N$bad"; fail=1; fi
    done
done

echo "== T8 (small). adaptive mode, lambda=0.01, 3 seeds: max error <= lambda =="
for gd in $GRAPHS; do
    g=${gd%%:*}; fl=${gd#*:}
    ./bin/brandes -g $tmp/$g.txt $fl -o $tmp/ex.txt > /dev/null
    for v in S1 P1 P2; do
        for T in 1 $MAXT; do
            [ $v = S1 ] && [ $T != 1 ] && continue
            res=""
            for s in 1 2 3; do
                OMP_NUM_THREADS=$T ./bin/kadabra -v $v -g $tmp/$g.txt $fl -l 0.01 -s $s -o $tmp/ap.txt > /dev/null
                r=$(python3 scripts/compare.py $tmp/ex.txt $tmp/ap.txt --lambda 0.01)
                [[ "$r" == *within_lambda=1* ]] || fail=1
                res="$res $(echo "$r" | grep -o 'max_abs_err=[^ ]*' | cut -d= -f2)"
            done
            echo "  $g $v T=$T max_err:$res"
        done
    done
done

echo "== hand-checked graphs with P1/P2 ($MAXT threads) =="
for f in path5 star5 square bridge; do
    ./bin/brandes -g tests/$f.txt -o $tmp/ex.txt > /dev/null
    for v in P1 P2; do
        OMP_NUM_THREADS=$MAXT ./bin/kadabra -v $v -g tests/$f.txt -l 0.01 -o $tmp/ap.txt > /dev/null
        r=$(python3 scripts/compare.py $tmp/ex.txt $tmp/ap.txt --lambda 0.01)
        echo "  $f $v: $r"; [[ "$r" == *within_lambda=1* ]] || fail=1
    done
done

rm -rf $tmp
[ $fail = 0 ] && echo "ALL OPENMP TESTS PASSED" || { echo "SOME OPENMP TESTS FAILED"; exit 1; }
