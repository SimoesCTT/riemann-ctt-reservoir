#!/bin/bash
# V9 restart-safe runner. Usage: run_v9.sh lorenz
#        run_v9.sh sanity <candidate> <baseline>
# Appends V9 lines to benchmarks/results_v9_<task>.txt; skips
# (variant,task,seed) already present. Binary: /tmp/bench_v9_bin
# (built from rust/examples/bench_v9.rs, smoke-identical to V8).
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=benchmarks/.bench_v9_bin
run_block() { # task variant lo hi_excl
  local task=$1 variant=$2 lo=$3 hi=$4
  local out="benchmarks/results_v9_${task}.txt"
  touch "$out"
  local missing=0 s
  for ((s=lo; s<hi; s++)); do
    grep -q "^V9 $variant $task $s " "$out" || missing=1
  done
  if [ "$missing" = 0 ]; then echo "skip $variant $task $lo-$((hi-1))"; return; fi
  echo "run $variant $task $lo-$((hi-1)) $(date -Is)"
  # Run whole block; dedupe on append (deterministic values).
  "$BIN" run "$task" "$lo" "$hi" "$variant" 2>>"benchmarks/results_v9_${task}.log" \
    | while read -r line; do
        set -- $line
        grep -q "^V9 $2 $3 $4 " "$out" || echo "$line" >> "$out"
      done
}
if [ "${1:-}" = "lorenz" ]; then
  run_block lorenz frozen 171 203
  for lo in 171 175 179 183 187 191 195 199; do
    hi=$((lo+4)); [ "$hi" -gt 203 ] && hi=203
    for v in evo11 cma evo_cv4 cma_cv4; do
      run_block lorenz "$v" "$lo" "$hi"
    done
  done
elif [ "${1:-}" = "sanity" ]; then
  cand=$2; base=$3
  for task in narma memory; do
    for lo in 203 207 211; do
      hi=$((lo+4)); [ "$hi" -gt 213 ] && hi=213
      run_block "$task" "$base" "$lo" "$hi"
      run_block "$task" "$cand" "$lo" "$hi"
    done
  done
else
  echo "usage: run_v9.sh lorenz | sanity <cand> <base>" >&2; exit 2
fi
echo "DONE $* $(date -Is)"
wc -l benchmarks/results_v9_*.txt
