#!/bin/bash
# Round 3: build one experimental MLX with several ways of reading the SDPA mask
# and compare them against the original kernel in the same process.
#
#   ./m2_check/run.sh
#
# Builds in m2_check/work and writes a summary to a new folder in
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
REV=$(git rev-parse HEAD)
mkdir -p "$WORK" "$OUT"

step "Checking that the kernels compile"
# The flags from mlx/backend/metal/kernels/CMakeLists.txt.
xcrun -sdk macosx metal -x metal -Wall -Wextra -fno-fast-math \
  -Wno-c++17-extensions -Wno-c++20-extensions -Wmetal-addr-spaces -I"$ROOT" \
  -c mlx/backend/metal/kernels/scaled_dot_product_attention.metal \
  -o "$WORK/check.air" >"$OUT/compile.log" 2>&1 || {
  grep -A 6 "error:" "$OUT/compile.log" | head -80 >&2
  die "The kernels do not compile. Please paste everything above."
}
echo "ok, $(grep -c "warning:" "$OUT/compile.log" || true) warnings"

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
    "$env/bin/python" -m pip install -q numpy pytest pytest-xdist setuptools &&
    "$env/bin/python" -m pip install -v --force-reinstall --no-deps "$src"; } \
    >"$log" 2>&1 || { tail -30 "$log" >&2; die "The $1 build failed."; }
  "$env/bin/python" -c 'import mlx.core as mx; assert mx.metal.is_available()' ||
    die "The $1 build cannot use the GPU."
  echo "$2" >"$env/built"
}
build lab "$REV"
LAB=$WORK/env-lab/bin/python
cd "$WORK/lab"

step "Attention tests with each switch"
# The no_copy test only passes when the heads share the mask.
for switch in 0 16 20 24 28 17 21 25 29; do
  log=$OUT/test-switch-$(printf %02d $switch).log
  MLX_SDPA_MASK_LAB=$switch METAL_DEVICE_WRAPPER_TYPE=1 METAL_DEBUG_ERROR_MODE=0 \
    "$LAB" -m pytest -q -rfE --tb=short python/tests/test_fast_sdpa.py \
    -k "not no_copy" >"$log" 2>&1 || true
  echo "switch $switch: $(tail -1 "$log")"
done

step "Correctness and thread limits of each version"
"$LAB" "$ROOT/m2_check/lab.py" check "$OUT/check.json" || true

step "Benchmark (keep the laptop plugged in and otherwise idle)"
"$LAB" "$ROOT/m2_check/lab.py" bench "$OUT/bench.json" || true

step "Summary"
"$LAB" "$ROOT/m2_check/lab.py" report "$OUT"
echo "Saved to $RESULTS/summary.md"
