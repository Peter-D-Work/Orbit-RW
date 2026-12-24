# GPU CI options

Status: decision note. No runner is configured. `ci.yml` stays CPU-only.

## Problem

GPU tests (terrain, actuator dynamics, backlash PPO/protocol/ONNX, and the other `*_gpu.py` modules in `engine-mjlab/tests`) do not run in CI. They run only on the local machine, a WSL2 host with an RTX 4060 8 GB. A regression in those paths can merge unnoticed. `scripts/preflight.sh --gpu` covers them locally, but only when the owner runs it.

## Options

### 1. GitHub-hosted GPU runners

- Cost: GPU runner minutes are billed per minute and cost more than standard runners. Costs grow with every PR run, and the GPU tests plus the mjlab and torch install take several minutes per run.
- Availability and queue: GPU larger runners are limited, and jobs can wait in a queue. Required status checks then block merges for that wait.
- Security: GitHub-hosted runners are ephemeral and isolated, so fork-PR code is less of a concern than with self-hosted runners.
- Plan gating: larger runners need a plan or billing setup on the account or organization.

### 2. Self-hosted runner on the local WSL2 RTX 4060

- Cost: no per-minute fee. Hardware, power, and maintenance are on the owner.
- Security: this repository is public. A workflow triggered by a fork PR runs arbitrary code from that fork on the machine, including code that reads the runner's credentials or network. Mitigations are required before this option is acceptable:
  - Require approval for workflows from outside contributors. This is a repository setting.
  - Use ephemeral runners that are destroyed after each job, so nothing persists between runs.
  - Restrict the runner to trusted branches, such as `main` and branches pushed by the owner, and never run it on `pull_request` from forks.
  - Keep the runner in a separate WSL distro or VM, and keep secrets out of its environment.
- Availability: the machine must be on, awake, and connected. Sleep or reboot drops the job.
- Limit: 8 GB VRAM. Some GPU tests may need more memory than CI can give, and the results would differ from the owner's run.

### 3. Stay local-only with the preflight `--gpu` flag

- Cost: none.
- Security: no outside code runs on any machine.
- Coverage: GPU tests run only when the owner runs the script. Nothing enforces it on a PR.

## Recommendation

Stay local-only for now, using `scripts/preflight.sh --gpu` before opening a PR. The only contributor is the repository owner, so the fork-PR risk of a self-hosted runner has no current benefit to weigh against it. Revisit when contributors beyond the owner appear. At that point, prefer a self-hosted runner only with the approval gate, ephemeral runners, and trusted-branch restriction listed above. Hosted GPU runners are the fallback if the local machine cannot stay available.
