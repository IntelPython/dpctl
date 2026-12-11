#!/bin/bash
# Runs dpctl's tests in a loop until a deadline and records every run that
# stalls, with its log and the native and Python stacks of all threads.
#
# usage: hang_probe.sh TARGET DEADLINE_SECS STALL_SECS OUT_DIR
#   TARGET is a module for pytest --pyargs, such as dpctl or
#   dpctl.tests.test_sycl_usm
set -u
target=$1
deadline=$2
stall=$3
out=$4
mkdir -p "$out"
work=$(mktemp -d)
cd "$work" || exit 1

export SYCL_CACHE_PERSISTENT=1
export OCL_ICD_FILENAMES="$CONDA_PREFIX/lib/intel-ocl-cpu/libintelocl.so"

runs=0
passed=0
failed=0
hung=0
end=$((SECONDS + deadline))
while [ "$SECONDS" -lt "$end" ]; do
  runs=$((runs + 1))
  log="$work/run_$runs.log"
  python -m pytest -v -p no:cacheprovider --pyargs "$target" \
    -k "not test_c_headers and not test_cython_api" > "$log" 2>&1 &
  pid=$!
  waited=0
  while kill -0 "$pid" 2> /dev/null && [ "$waited" -lt "$stall" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 "$pid" 2> /dev/null; then
    hung=$((hung + 1))
    stacks="$out/hang_$runs.stacks"
    {
      echo "last test: $(grep -E 'PASSED|FAILED|SKIPPED' "$log" | tail -1)"
      echo "===== py-spy"
      sudo -n "$(command -v py-spy)" dump --native --pid "$pid"
      echo "===== gdb"
      sudo -n gdb -p "$pid" -batch -ex "set pagination off" \
        -ex "thread apply all bt"
    } > "$stacks" 2>&1
    cp "$log" "$out/hang_$runs.log"
    kill -9 "$pid"
    wait "$pid" 2> /dev/null
    echo "run $runs: HANG after $(grep -E 'PASSED|FAILED|SKIPPED' "$log" | tail -1)"
  elif wait "$pid"; then
    passed=$((passed + 1))
    echo "run $runs: ok $(tail -1 "$log")"
  else
    failed=$((failed + 1))
    cp "$log" "$out/failed_$runs.log"
    echo "run $runs: FAILED $(tail -1 "$log")"
  fi
  rm -f "$log"
done

summary="runs=$runs passed=$passed failed=$failed hung=$hung"
echo "$summary"
echo "$summary" > "$out/summary.txt"
[ "$hung" -eq 0 ] && [ "$failed" -eq 0 ]
