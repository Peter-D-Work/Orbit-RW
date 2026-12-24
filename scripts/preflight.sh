#!/usr/bin/env bash
# Local CI-parity preflight.
#
# Runs the same commands as the five required jobs in .github/workflows/ci.yml,
# using the same environments where practical, plus the line-ending check.
# Runs from any working directory. Exits non-zero if any stage failed.
#
# Usage:
#   scripts/preflight.sh [--only <stage>[,<stage>]] [--skip <stage>[,<stage>]]
#                        [--fast] [--gpu] [--fail-fast] [--base <ref>]
#
# Stages: backend, engine-mjlab, frontend, playwright, onnx-cpu, line-endings
#
# --fast        skip `npm ci` when frontend/node_modules already exists
# --gpu         also run the full-environment engine-mjlab tests with -rs and
#               fail if any test whose name contains "gpu" was skipped
# --fail-fast   stop after the first failing stage
# --base <ref>  base ref for the line-ending check (default: origin/main)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ALL_STAGES=(backend engine-mjlab frontend playwright onnx-cpu line-endings)
ONLY=""
SKIP=""
FAST=0
GPU=0
FAIL_FAST=0
BASE="origin/main"

usage() {
  sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
  echo "preflight: $*" >&2
  exit 2
}

split_list() {
  # Print each comma-separated item on its own line.
  printf '%s\n' "$1" | tr ',' '\n' | sed '/^$/d'
}

validate_stage() {
  local name="$1" known
  for known in "${ALL_STAGES[@]}"; do
    [[ "$name" == "$known" ]] && return 0
  done
  die "unknown stage '$name' (known: ${ALL_STAGES[*]})"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      [[ $# -ge 2 ]] || die "--only needs a value"
      ONLY="$2"; shift 2 ;;
    --skip)
      [[ $# -ge 2 ]] || die "--skip needs a value"
      SKIP="$2"; shift 2 ;;
    --base)
      [[ $# -ge 2 ]] || die "--base needs a value"
      BASE="$2"; shift 2 ;;
    --fast) FAST=1; shift ;;
    --gpu) GPU=1; shift ;;
    --fail-fast) FAIL_FAST=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

if [[ -n "$ONLY" ]]; then
  while read -r s; do validate_stage "$s"; done < <(split_list "$ONLY")
fi
if [[ -n "$SKIP" ]]; then
  while read -r s; do validate_stage "$s"; done < <(split_list "$SKIP")
fi

stage_selected() {
  local name="$1" s
  if [[ -n "$ONLY" ]]; then
    while read -r s; do [[ "$s" == "$name" ]] && return 0; done < <(split_list "$ONLY")
    return 1
  fi
  if [[ -n "$SKIP" ]]; then
    while read -r s; do [[ "$s" == "$name" ]] && return 1; done < <(split_list "$SKIP")
  fi
  return 0
}

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/orbit-preflight.XXXXXX")"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

# Result rows: "name|status|seconds|detail"
RESULTS=()
FAILED=0
STOP=0

record() { RESULTS+=("$1|$2|$3|$4"); }

# run_stage <name> <function> [selector-name]
# The stage runs in a subshell with errexit on, so the first failing command
# fails the stage. Other stages still run unless --fail-fast is set.
# selector-name defaults to name; the GPU run is selected with engine-mjlab.
run_stage() {
  local name="$1" fn="$2" selector="${3:-$1}" start end rc
  if [[ "$STOP" -eq 1 ]]; then
    record "$name" "NOT RUN" "-" "stopped by --fail-fast"
    return 0
  fi
  if ! stage_selected "$selector"; then
    record "$name" "SKIP" "-" "not selected"
    return 0
  fi
  echo
  echo "==== [$name] ===="
  start=$(date +%s)
  rc=0
  ( set -euo pipefail; "$fn" ) || rc=$?
  end=$(date +%s)
  if [[ $rc -eq 0 ]]; then
    record "$name" "PASS" "$((end - start))" ""
  else
    record "$name" "FAIL" "$((end - start))" "exit $rc"
    FAILED=1
    if [[ "$FAIL_FAST" -eq 1 ]]; then STOP=1; fi
  fi
}

# ---------------------------------------------------------------- backend
# ci.yml: uv python install 3.12; uv sync --frozen --python 3.12;
#         uv run --frozen pytest
stage_backend() {
  cd "$REPO_ROOT/backend"
  uv python install 3.12
  uv sync --frozen --python 3.12
  uv run --frozen pytest
}

# ---------------------------------------------------------- engine-mjlab
# ci.yml: uv sync --frozen --only-group ci --python 3.12 (CPU-only group);
#         uv run --no-sync pytest --ignore=tests/test_onnx_consistency.py
# A fresh venv outside the repo keeps torch/mjlab out, so top-level imports
# fail here the same way they fail on the runner.
stage_engine_mjlab() {
  cd "$REPO_ROOT/engine-mjlab"
  local venv="$TMP_ROOT/engine-ci-venv"
  uv python install 3.12
  UV_PROJECT_ENVIRONMENT="$venv" uv sync --frozen --only-group ci --python 3.12
  UV_PROJECT_ENVIRONMENT="$venv" uv run --no-sync pytest --ignore=tests/test_onnx_consistency.py
}

# Optional, only with --gpu: full environment (torch, mjlab, warp) in the
# default .venv. Skipped GPU tests are a failure, because no GPU runs in CI.
stage_engine_mjlab_gpu() {
  cd "$REPO_ROOT/engine-mjlab"
  local log="$TMP_ROOT/engine-gpu.log" skipped
  uv python install 3.12
  uv sync --frozen --python 3.12
  set +e
  uv run --frozen pytest -rs 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  skipped=$(grep -E '^SKIPPED' "$log" | grep -i 'gpu' || true)
  if [[ -n "$skipped" ]]; then
    echo "preflight: GPU tests were skipped:" >&2
    echo "$skipped" >&2
    return 1
  fi
  return "$rc"
}

# ------------------------------------------------------------- frontend
# ci.yml: npm ci; npm test (vitest); npm run build (tsc -b && vite build).
# The issue also asks for `npx tsc --noEmit -p .`, so that runs too.
stage_frontend() {
  cd "$REPO_ROOT/frontend"
  if [[ "$FAST" -eq 1 && -d node_modules ]]; then
    echo "--fast: node_modules present, skipping npm ci"
  else
    npm ci
  fi
  npm test
  npx tsc --noEmit -p .
  npm run build
}

# ------------------------------------------------------------ playwright
# ci.yml: backend uv sync; frontend npm ci; playwright install chromium;
#         CI=true ORBIT_WORKSPACE=<tmp> npm run test:e2e
# `--with-deps` is skipped because it needs root; locally the browser is
# expected to be installed already.
stage_playwright() {
  local ws="$TMP_ROOT/orbit-e2e-workspace"
  (cd "$REPO_ROOT/backend" && uv python install 3.12 && uv sync --frozen --python 3.12)
  cd "$REPO_ROOT/frontend"
  if [[ "$FAST" -eq 1 && -d node_modules ]]; then
    echo "--fast: node_modules present, skipping npm ci"
  else
    npm ci
  fi
  npx playwright install chromium
  CI=true ORBIT_WORKSPACE="$ws" npm run test:e2e
}

# -------------------------------------------------------------- onnx-cpu
# ci.yml: uv venv --python 3.12 .venv-onnx; CPU torch from the PyTorch CPU
# index; onnxruntime; pytest tests/test_onnx_consistency.py.
# The venv lives in a temp dir, so the repo tree stays clean.
stage_onnx_cpu() {
  cd "$REPO_ROOT/engine-mjlab"
  local venv="$TMP_ROOT/venv-onnx"
  uv python install 3.12
  uv venv --python 3.12 "$venv"
  uv pip install --python "$venv" "pytest>=8.3.0,<9.0.0" "numpy>=2.0" "onnx>=1.16"
  # CPU wheels only. Do not use the default CUDA torch index.
  uv pip install --python "$venv" torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python "$venv" "onnxruntime>=1.24.4"
  "$venv/bin/python" -c "import torch; assert not torch.cuda.is_available(); print(torch.__version__)"
  "$venv/bin/python" -m pytest tests/test_onnx_consistency.py -v
}

# ------------------------------------------------------- line-endings
# scripts/check_line_endings.py against the base ref (read-only), plus its
# unit tests in the backend env (pytest is already locked there).
stage_line_endings() {
  cd "$REPO_ROOT"
  python3 scripts/check_line_endings.py --base "$BASE"
  uv run --frozen --project backend python -m pytest scripts/tests -q -p no:cacheprovider
}

run_gpu_stage() {
  # --gpu adds the full-environment engine-mjlab run next to the CPU run.
  if [[ "$GPU" -eq 1 ]]; then
    run_stage "engine-mjlab-gpu" stage_engine_mjlab_gpu "engine-mjlab"
  fi
}

run_stage "backend" stage_backend
run_stage "engine-mjlab" stage_engine_mjlab
run_gpu_stage
run_stage "frontend" stage_frontend
run_stage "playwright" stage_playwright
run_stage "onnx-cpu" stage_onnx_cpu
run_stage "line-endings" stage_line_endings

echo
echo "==== preflight summary ===="
printf '%-18s %-9s %8s  %s\n' "STAGE" "RESULT" "SECONDS" "DETAIL"
printf '%-18s %-9s %8s  %s\n' "-----" "------" "-------" "------"
for row in "${RESULTS[@]}"; do
  IFS='|' read -r name status secs detail <<<"$row"
  printf '%-18s %-9s %8s  %s\n' "$name" "$status" "$secs" "$detail"
done

if [[ "$FAILED" -ne 0 ]]; then
  echo
  echo "preflight: FAILED"
  exit 1
fi
echo
echo "preflight: all selected stages passed"
