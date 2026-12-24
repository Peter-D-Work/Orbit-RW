# Git workflow

ORBIT (`Orbit-RW`) uses a PR-gated `main` after ORW-15 (PET-47).

## Branching

- Start every change from the latest `main`.
- Branch name must match the Linear issue `gitBranchName` (for example `peterd8201221/pet-47-orw-15-add-cpu-ci-and-graphics-fallback`).
- Do not commit directly to `main`. Do not force-push `main`.

## Pull requests

- Open a Pull Request into `main` for every change.
- Wait for the CPU CI workflow (`.github/workflows/ci.yml`) to pass before merging.
- Required status checks: `backend`, `engine-mjlab`, `frontend`, `playwright`, `onnx-cpu`.
- Branch protection applies to everyone, including repository admins.
- A second human approval is not required; CI green is the merge gate.

## CI scope

- CI runs on `ubuntu-latest` only: backend pytest, engine-mjlab CPU unit tests, frontend Vitest, Playwright smoke, and the dedicated ONNX CPU consistency job.
- `onnx-cpu` installs CPU-only PyTorch + onnxruntime (no CUDA wheels) and compares a tiny fixed MLP export against ONNX Runtime (`max abs error < 1e-5`).
- No GPU runners, no `nvidia-smi`, no CUDA wheels, no mjlab GPU training / EGL evaluation video in this workflow.
- Feature PRs that fit existing jobs add their tests in the same PR.
- New workflow dependencies or jobs get a dedicated CI sub-issue (for example ORW-05a / ORW-06a / ORW-12a).

## Local preflight

`scripts/preflight.sh` runs the same commands as the five required CI jobs, plus the line-ending check, on your machine before you open a PR.

```bash
scripts/preflight.sh                       # all stages
scripts/preflight.sh --only backend,frontend
scripts/preflight.sh --skip onnx-cpu       # skip the torch CPU download
scripts/preflight.sh --fast                # skip npm ci if node_modules exists
scripts/preflight.sh --gpu                 # also run GPU tests locally
scripts/preflight.sh --fail-fast           # stop at the first failing stage
scripts/preflight.sh --base origin/main    # base ref for the line-ending check
```

- Stages: `backend`, `engine-mjlab`, `frontend`, `playwright`, `onnx-cpu`, `line-endings`.
- `engine-mjlab` runs in a fresh CPU-only venv (`uv sync --only-group ci`), so a top-level `import torch` fails here as it does in CI.
- `line-endings` runs `scripts/check_line_endings.py` against the base ref. It fails when a changed file switches between CRLF and LF or becomes mixed. It does not modify files.
- Stages keep running after a failure. The script prints a summary table and exits non-zero if any stage failed.
- `--gpu` adds a full-environment engine-mjlab run with `pytest -rs`. It fails if any test whose name contains `gpu` was skipped. GPU tests run only locally, on the RTX 4060. CI has no GPU runner, so `--gpu` is the only check for them.

## Branch protection (required on `main`)

Enable after the CI workflow exists on `main`:

1. Require a pull request before merging.
2. Require the CI status checks above (including `onnx-cpu` after ORW-12a / PET-50).
3. Do not allow bypassing the above rules.
4. Block force pushes to `main`.

Private repositories need GitHub Pro (or public visibility) before these rules can be enabled.
