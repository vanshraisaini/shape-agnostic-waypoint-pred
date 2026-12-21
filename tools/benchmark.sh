#!/usr/bin/env bash
# Fixed 2D closed-loop benchmark (440 episodes), for comparing policies on identical episodes.
#
#   tools/benchmark.sh <name> --checkpoint runs/option_b/best_epoch34.pt [closed_loop options, e.g. --guide]
#   python tools/compare_runs.py outputs/bench_v1/<name_a> outputs/bench_v1/<name_b>
#
# Parts (seeds 5000+, never used for data, tuning or the earlier tests):
#   <world>   60 episodes in each of gates, street, warehouse, house, park; robots from the training shape families
#   presets   140 episodes: the 7 hand-made robots (20 each) in the usual world mix
# Results: outputs/bench_v1/<name>/<part>/ (summary.json, episodes.csv). No plots or videos.
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
P=${PYTHON:-~/.venvs/erl/bin/python}
out=bench_v1/$name
mkdir -p outputs/$out
part() {   # part, seed offset, episodes, extra options
  local p=$1 off=$2 n=$3; shift 3
  $P -m shape_agnostic.closed_loop --plots 0 --episodes $n --set eval.seed_offset=$off --name $out/$p "$@" \
    > outputs/$out/$p.log 2>&1 && echo "[bench] $name $p done" || { echo "[bench] $name $p FAILED (see outputs/$out/$p.log)"; return 1; }
}
pids=()
i=0
for w in gates street warehouse house park; do
  part $w $((5000 + 100 * i)) 60 --worlds $w "$@" & pids+=($!)
  i=$((i + 1))
done
part presets 6000 140 --shapes jackal small_disc big_disc long_cart wide_bot arm_left plough "$@" & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
