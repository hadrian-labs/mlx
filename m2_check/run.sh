#!/bin/bash
# Compare MLX before and after the SDPA mask change on Apple silicon.
#
#   ./m2_check/run.sh
#
# Builds both versions in m2_check/work and writes a summary to a new folder in
# m2_check/results. Installs nothing outside m2_check, deletes nothing, and
# reuses finished builds.
set -euo pipefail
if [[ -z "${M2_AWAKE:-}" ]]; then
  export M2_AWAKE=1
  exec caffeinate -i /bin/bash "$0" "$@"
fi

cd "$(dirname "$0")/.."
ROOT=$PWD
WORK=$ROOT/m2_check/work
RESULTS=m2_check/results/$(date +%Y%m%d-%H%M%S)
OUT=$ROOT/$RESULTS
BASE_REV=dc57a4699930bb992b7add01b652207a27971dea

die() { echo "ERROR: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }

step "Checking tools"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] ||
  die "Run this in a native (not Rosetta) terminal on an Apple silicon Mac."
xcrun -sdk macosx metal --version >/dev/null 2>&1 ||
  die "Metal compiler not found. Install Xcode, open it once, then run:
  sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
  xcodebuild -downloadComponent MetalToolchain"
PY=
for p in python3.13 python3.12 python3.11 python3.14 python3; do
  if command -v "$p" >/dev/null &&
    "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    PY=$p
    break
  fi
done
[[ -n "$PY" ]] || die "Python 3.11 or later not found. Try: brew install python@3.13"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] ||
  die "Commit or stash your changes first. This script tests commits."
PATCHED_REV=$(git rev-parse HEAD)
mkdir -p "$WORK" "$OUT"

build() { # name revision
  local src=$WORK/$1 env=$WORK/env-$1 log=$OUT/build-$1.log
  if [[ "$(cat "$env/built" 2>/dev/null || true)" == "$2" ]]; then
    echo "$1: already built"
    return
  fi
  step "Building $1 (${2:0:10}), log in $RESULTS/build-$1.log"
  if [[ -d "$src" ]]; then
    git -C "$src" checkout -q --detach "$2"
  else
    git worktree add -q --detach "$src" "$2"
  fi
  [[ -d "$env" ]] || "$PY" -m venv "$env"
  { "$env/bin/python" -m pip install -q --upgrade pip &&
    "$env/bin/python" -m pip install -q numpy pytest pytest-xdist &&
    "$env/bin/python" -m pip install -v --force-reinstall --no-deps "$src"; } \
    >"$log" 2>&1 || { tail -30 "$log" >&2; die "The $1 build failed."; }
  "$env/bin/python" -c 'import mlx.core as mx; assert mx.metal.is_available()' ||
    die "The $1 build cannot use the GPU."
  echo "$2" >"$env/built"
}
build base "$BASE_REV"
build patched "$PATCHED_REV"

BASE=$WORK/env-base/bin/python
PATCHED=$WORK/env-patched/bin/python
cd "$WORK/patched"

run_tests() { # log python args...
  local log=$OUT/$1.log py=$2
  shift 2
  # The same Metal API validation settings as the MLX CI.
  METAL_DEVICE_WRAPPER_TYPE=1 METAL_DEBUG_ERROR_MODE=0 \
    "$py" -m pytest -q -rfE --tb=short "$@" >"$log" 2>&1 || true
  tail -1 "$log"
}
NEW="batched_mask_strides or batched_transposed_query or broadcast_mask_no_copy"
NEW="$NEW or 2pass_threadgroup_limit"
SDPA=python/tests/test_fast_sdpa.py

step "New tests on base (the no_copy test should fail)"
run_tests test-1-new-on-base "$BASE" "$SDPA" -k "$NEW"
step "New tests on patched"
run_tests test-2-new-on-patched "$PATCHED" "$SDPA" -k "$NEW"
step "Full Python test suite on patched"
run_tests test-3-all-on-patched "$PATCHED" -n 4
failed=$(sed -n 's/^FAILED \([^ ]*\).*/\1/p' "$OUT/test-3-all-on-patched.log" | sort -u)
if [[ -n "$failed" ]]; then
  step "Rerunning the failed tests, one at a time, on both builds"
  # shellcheck disable=SC2086
  run_tests test-4-rerun-on-patched "$PATCHED" $failed
  # shellcheck disable=SC2086
  run_tests test-5-rerun-on-base "$BASE" $failed
fi

for b in base patched; do
  py=$WORK/env-$b/bin/python
  step "Kernel sweep on $b"
  "$py" "$ROOT/m2_check/probe.py" sweep "$OUT/sweep-$b.json" || true
  step "Mask offsets past 2^31 on $b"
  "$py" "$ROOT/m2_check/probe.py" offsets "$OUT/offsets-$b.json" || true
done

step "Benchmark (keep the laptop plugged in and otherwise idle)"
i=0
for b in base patched patched base base patched; do
  i=$((i + 1))
  for mask in bool none; do
    "$WORK/env-$b/bin/python" benchmarks/python/sdpa_vector_bench.py \
      --batch 8 --mask "$mask" --dtype bfloat16 --rounds 3 --iterations 15 \
      --shape 32,8,1000,128 --shape 32,8,4096,128 --shape 32,8,8192,128 \
      >"$OUT/bench-$b-$mask-$i.txt"
  done
  echo "round $i of 6 done"
done

step "Summary"
"$PATCHED" "$ROOT/m2_check/probe.py" report "$OUT"
echo "Saved to $RESULTS/summary.md"
