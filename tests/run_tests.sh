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

rm -rf $tmp
[ $fail = 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
