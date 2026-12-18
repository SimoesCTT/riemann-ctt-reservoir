#!/bin/bash
# V10 restart-safe runner: Lorenz seeds 213-222, variants frozen evo11 cma evo_ro cma_ro
# Sanity mode: run_v10.sh sanity <candidate> <baseline>  (seeds 223-232)
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=benchmarks/.bench_v10_bin
run_block() {
  local task=$1 variant=$2 lo=$3 hi=$4
  local out="benchmarks/results_v10_${task}.txt"
  touch "$out"
  local missing=0 s
  for ((s=lo; s<hi; s++)); do grep -q "^V10 $variant $task $s " "$out" || missing=1; done
  if [ "$missing" = 0 ]; then echo "skip $variant $task $lo-$((hi-1))"; return; fi
  echo "run $variant $task $lo-$((hi-1)) $(date -Is)"
  "$BIN" run "$task" "$lo" "$hi" "$variant" 2>>"benchmarks/results_v10_${task}.log" \
    | while read -r line; do set -- $line
        grep -q "^V10 $2 $3 $4 " "$out" || echo "$line" >> "$out"; done
}
if [ "${1:-}" = "lorenz" ]; then
  run_block lorenz frozen 213 223
  for lo in 213 217 221; do hi=$((lo+4)); [ "$hi" -gt 223 ] && hi=223
    for v in evo11 cma evo_ro cma_ro; do run_block lorenz "$v" "$lo" "$hi"; done
  done
elif [ "${1:-}" = "sanity" ]; then
  for task in narma memory; do
    for lo in 223 227 231; do hi=$((lo+4)); [ "$hi" -gt 233 ] && hi=233
      run_block "$task" "$3" "$lo" "$hi"; run_block "$task" "$2" "$lo" "$hi"; done
  done
else echo "usage: run_v10.sh lorenz | sanity <cand> <base>" >&2; exit 2; fi
echo "DONE $* $(date -Is)"; wc -l benchmarks/results_v10_*.txt
