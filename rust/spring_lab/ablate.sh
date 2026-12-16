#!/usr/bin/env bash
# Ablations of the spring relaxation, one change from the default at a time, on 10 pairs
# per dataset. Rows are appended to target/spring_lab/results.csv under each label.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=./target/release/spring_lab
run() {
    local label=$1
    shift
    echo "== $label: $*"
    "$bin" --limit 10 --quiet --label "$label" "$@" | grep -E "relaxed|plain"
}
run "default"
run "data only (k=0)" --k 0
run "fixed rest (no plasticity)" --no-plastic
run "plain springs (no robust)" --robust off
run "robust 1px" --robust 1
run "robust 4px" --robust 4
run "edge weight 0.1" --edge 0.1
run "length springs" --springs length
run "k 0.03" --k 0.03
run "k 0.3" --k 0.3
run "radius 7" --radius 7
run "blur 0.5" --blur 0.5
run "blur 2" --blur 2
