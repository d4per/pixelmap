#!/usr/bin/env bash
# Remedies for the stiff relaxation's faults (corners smoothed, no-match areas mapped and
# tugging their neighbours), on 10 pairs per dataset. Rows go to target/spring_lab/diag/remedy.txt
# and, as always, target/spring_lab/results.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
bin=./target/release/spring_lab
out=target/spring_lab/diag/remedy.txt
mkdir -p "$(dirname "$out")"
: > "$out"
run() {
    local label=$1
    shift
    echo "== $label: $*" >> "$out"
    "$bin" --limit 10 --quiet --label "$label" "$@" 2>/dev/null | grep -E "relaxed|off  " >> "$out"
}
U="--k 10 --robust 20"
R='e_norm>0.3,pull>2.5'
run "U base" $U
run "U mask invalid" $U --cut "dilate=0" --cut-outer 0 --mask
run "U mask e_norm>0.3" $U --cut "e_norm>0.3" --cut-outer 0 --mask
run "U mask $R" $U --cut "$R" --cut-outer 0 --mask
run "U mask dist>2" $U --cut "dist>2" --cut-outer 0 --mask
run "U cut $R +8, mask" $U --cut "$R" --cut-outer 8 --mask
run "U cut $R dilate1 +8, mask" $U --cut "$R,dilate=1" --cut-outer 8 --mask
run "U stage2 0.3,2,16" $U --stage2 0.3,2,16
run "U cut $R +8, stage2, mask" $U --cut "$R" --cut-outer 8 --stage2 0.3,2,16 --mask
run "D base"
run "D cut $R +8, mask" --cut "$R" --cut-outer 8 --mask
echo finished >> "$out"
