#!/usr/bin/env bash
# Round 2 of the remedies for the stiff relaxation's faults (corners smoothed, no-match areas mapped and
# tugging their neighbours), on 10 pairs per dataset. Rows go to target/spring_lab/diag/remedy.txt
# and, as always, target/spring_lab/results.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
bin=./target/release/spring_lab
out=target/spring_lab/diag/remedy2.txt
mkdir -p "$(dirname "$out")"
: > "$out"
run() {
    local label=$1
    shift
    echo "== $label: $*" >> "$out"
    "$bin" --limit 10 --quiet --label "$label" "$@" 2>/dev/null | grep -E "relaxed|off  " >> "$out"
}
U="--k 10 --robust 20"
S="--stage2 0.3,2,16"
H1='dist>0&e_norm>0.3'
H2='dist>0&e_norm>0.15'
run "U s2 0.3,2,32" $U --stage2 0.3,2,32
run "U s2 0.1,2,16" $U --stage2 0.1,2,16
run "U s2, mask invalid" $U --cut "dilate=0" --cut-outer 0 $S --mask
run "U cut $H1 +8, mask" $U --cut "$H1" --cut-outer 8 --mask
run "U cut $H1 +8, s2, mask" $U --cut "$H1" --cut-outer 8 $S --mask
run "U cut $H2 +8, s2, mask" $U --cut "$H2" --cut-outer 8 $S --mask
run "D cut $H1 +8, mask" --cut "$H1" --cut-outer 8 --mask
echo finished >> "$out"
