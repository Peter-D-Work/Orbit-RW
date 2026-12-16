"""PT/ONNX max abs error must stay under 1e-5 for a tiny stand-in MLP.

Used by the dedicated ``onnx-cpu`` CI job (CPU torch + onnxruntime).
The light ``engine-mjlab`` job ignores this file so it stays free of torch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")


ONNX_MAX_ABS_ERROR_THRESHOLD = 1e-5
FIXTURE_SEED = 0
INPUT_DIM = 4
HIDDEN = 8
OUTPUT_DIM = 2
NUM_SAMPLES = 8


def _build_tiny_mlp(*, seed: int = FIXTURE_SEED):
    import torch.nn as nn

    torch.manual_seed(seed)

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(INPUT_DIM, HIDDEN),
                nn.ELU(),
                nn.Linear(HIDDEN, OUTPUT_DIM),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    return TinyMLP().eval()


def _export_onnx(model, onnx_path: Path) -> None:
    dummy = torch.zeros(1, INPUT_DIM, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},
        dynamo=False,
    )


def _fixed_samples(*, seed: int = FIXTURE_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((1, INPUT_DIM), dtype=np.float32) for _ in range(NUM_SAMPLES)]


def _max_abs_errors(model, onnx_path: Path, samples: list[np.ndarray]) -> list[float]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed_name = session.get_inputs()[0].name
    errors: list[float] = []
    with torch.inference_mode():
        for sample in samples:
            pt = model(torch.from_numpy(sample)).detach().cpu().numpy()
            onnx_out = session.run(None, {feed_name: sample})[0]
            errors.append(
                float(np.max(np.abs(pt.astype(np.float64) - onnx_out.astype(np.float64))))
            )
    return errors


def test_tiny_mlp_pt_onnx_max_abs_error_below_threshold(tmp_path: Path) -> None:
    model = _build_tiny_mlp()
    onnx_path = tmp_path / "policy.onnx"
    _export_onnx(model, onnx_path)

    peak = max(_max_abs_errors(model, onnx_path, _fixed_samples()))
    assert peak < ONNX_MAX_ABS_ERROR_THRESHOLD, peak


def test_corrupted_pt_weights_fail_onnx_consistency(tmp_path: Path) -> None:
    """AC: deliberately corrupting a weight must make the check fail."""
    model = _build_tiny_mlp()
    onnx_path = tmp_path / "policy.onnx"
    _export_onnx(model, onnx_path)

    with torch.no_grad():
        first_weight = next(model.parameters())
        first_weight.add_(1.0)

    peak = max(_max_abs_errors(model, onnx_path, _fixed_samples()))
    assert peak >= ONNX_MAX_ABS_ERROR_THRESHOLD, peak
