#!/bin/bash
# Round 2: compare the original MLX (base), the first version of the SDPA mask
# change (v1) and the revised version (v2) on Apple silicon.
#
#   ./m2_check/run.sh
#
# Reuses the round 1 builds in m2_check/work, builds v2, and writes a summary to a new folder in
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
V1_REV=916fb9c072b65d26bd3aacdd449cbbd26c3bd8c0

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
V2_REV=$(git rev-parse HEAD)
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
# Round 1 called this build "patched".
build patched "$V1_REV"
build v2 "$V2_REV"
for e in base patched v2; do
  "$WORK/env-$e/bin/python" -m pip install -q setuptools
done

python_for() { # base, v1 or v2
  if [[ "$1" == v1 ]]; then echo "$WORK/env-patched/bin/python"; else echo "$WORK/env-$1/bin/python"; fi
}
V2=$(python_for v2)
cd "$WORK/v2"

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

step "New tests on v2"
run_tests test-1-new-on-v2 "$V2" "$SDPA" -k "$NEW"
step "Full Python test suite on v2"
run_tests test-2-all-on-v2 "$V2" -n 4

step "Repeating the round 1 failures 5 times on each version"
SUSPECTS="python/tests/test_eval.py::TestEval::test_donation_for_noops
python/tests/test_export_import.py::TestExportImport::test_leaks
python/tests/test_ops.py::TestOps::test_divmod
python/tests/test_quantized.py::TestQuantized::test_fp_qmm_non_multiple_of_32
python/tests/test_fft.py::TestFFT::test_hfft"
echo "$SUSPECTS" >"$OUT/repeat-names.txt"
for n in 1 2 3 4 5; do
  for b in base v1 v2; do
    # shellcheck disable=SC2086
    run_tests "repeat-$b-$n" "$(python_for $b)" $SUSPECTS
  done
done

for b in base v1 v2; do
  step "Kernel sweep on $b"
  "$(python_for $b)" "$ROOT/m2_check/probe.py" sweep "$OUT/sweep-$b.json" || true
done
step "Mask offsets past 2^31 on v2"
"$V2" "$ROOT/m2_check/probe.py" offsets "$OUT/offsets-v2.json" || true

step "Benchmark (keep the laptop plugged in and otherwise idle)"
i=0
for b in base v1 v2 v2 v1 base v1 base v2 v2 base v1; do
  i=$((i + 1))
  for mask in bool none; do
    # 1000 keys is measured first and last, in case the GPU is slow to speed up.
    "$(python_for $b)" benchmarks/python/sdpa_vector_bench.py \
      --batch 8 --mask "$mask" --dtype bfloat16 \
      --warmup 30 --rounds 3 --iterations 15 \
      --shape 32,8,1000,128 --shape 32,8,4096,128 --shape 32,8,8192,128 \
      --shape 32,8,1000,128 >"$OUT/bench-$b-$mask-$(printf %02d $i).txt"
  done
  echo "round $i of 12 done"
done

step "Summary"
"$V2" "$ROOT/m2_check/probe.py" report "$OUT"
echo "Saved to $RESULTS/summary.md"
