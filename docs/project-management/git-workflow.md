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

## Branch protection (required on `main`)

Enable after the CI workflow exists on `main`:

1. Require a pull request before merging.
2. Require the CI status checks above (including `onnx-cpu` after ORW-12a / PET-50).
3. Do not allow bypassing the above rules.
4. Block force pushes to `main`.

Private repositories need GitHub Pro (or public visibility) before these rules can be enabled.
