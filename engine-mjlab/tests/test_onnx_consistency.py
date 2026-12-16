"""PT/ONNX max abs error must stay under 1e-5 for a tiny stand-in MLP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")


ONNX_MAX_ABS_ERROR_THRESHOLD = 1e-5


def test_tiny_mlp_pt_onnx_max_abs_error_below_threshold(tmp_path: Path) -> None:
    import torch.nn as nn

    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    model = TinyMLP().eval()
    onnx_path = tmp_path / "policy.onnx"
    dummy = torch.zeros(1, 4, dtype=torch.float32)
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

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed_name = session.get_inputs()[0].name
    errors: list[float] = []
    with torch.inference_mode():
        for _ in range(8):
            sample = rng.standard_normal((1, 4), dtype=np.float32)
            pt = model(torch.from_numpy(sample)).detach().cpu().numpy()
            onnx_out = session.run(None, {feed_name: sample})[0]
            errors.append(float(np.max(np.abs(pt.astype(np.float64) - onnx_out.astype(np.float64)))))

    peak = max(errors)
    assert peak < ONNX_MAX_ABS_ERROR_THRESHOLD, peak
