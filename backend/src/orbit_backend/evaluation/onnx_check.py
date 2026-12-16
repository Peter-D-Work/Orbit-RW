"""PT vs ONNX numerical consistency helpers (onnxruntime).

Used by the export pipeline and by unit tests with tiny stand-in models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from orbit_backend.evaluation.manifest import ONNX_MAX_ABS_ERROR_THRESHOLD


def max_abs_error(
    pt_outputs: np.ndarray,
    onnx_outputs: np.ndarray,
) -> float:
    pt = np.asarray(pt_outputs, dtype=np.float64)
    onnx = np.asarray(onnx_outputs, dtype=np.float64)
    if pt.shape != onnx.shape:
        raise ValueError(f"shape mismatch: pt={pt.shape} onnx={onnx.shape}")
    return float(np.max(np.abs(pt - onnx)))


def compare_callables(
    *,
    pt_fn: Callable[[np.ndarray], np.ndarray],
    onnx_fn: Callable[[np.ndarray], np.ndarray],
    samples: list[np.ndarray],
) -> dict[str, Any]:
    errors: list[float] = []
    for sample in samples:
        pt_out = np.asarray(pt_fn(sample), dtype=np.float64)
        onnx_out = np.asarray(onnx_fn(sample), dtype=np.float64)
        errors.append(max_abs_error(pt_out, onnx_out))
    peak = max(errors) if errors else float("inf")
    return {
        "max_abs_error": float(peak),
        "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
        "passed": peak < ONNX_MAX_ABS_ERROR_THRESHOLD,
        "num_samples": len(samples),
        "backend": "onnxruntime",
        "per_sample": errors,
    }


def onnxruntime_session(onnx_path: Path) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx(session: Any, feed: dict[str, np.ndarray]) -> np.ndarray:
    outputs = session.run(None, feed)
    if not outputs:
        raise RuntimeError("onnxruntime returned no outputs")
    return np.asarray(outputs[0], dtype=np.float64)


def compare_torch_module_to_onnx(
    *,
    module: Any,
    onnx_path: Path,
    input_name: str,
    samples: list[np.ndarray],
) -> dict[str, Any]:
    """Compare a torch nn.Module against an ONNX graph on CPU."""
    import torch

    module = module.eval().to("cpu")
    session = onnxruntime_session(onnx_path)
    input_meta = session.get_inputs()[0]
    feed_name = input_meta.name or input_name

    def pt_fn(arr: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            tensor = torch.from_numpy(np.asarray(arr, dtype=np.float32))
            out = module(tensor)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out.detach().cpu().numpy()

    def onnx_fn(arr: np.ndarray) -> np.ndarray:
        return run_onnx(session, {feed_name: np.asarray(arr, dtype=np.float32)})

    return compare_callables(pt_fn=pt_fn, onnx_fn=onnx_fn, samples=samples)


def export_tiny_mlp_and_check(
    *,
    onnx_path: Path,
    input_dim: int = 4,
    hidden: int = 8,
    output_dim: int = 2,
    num_samples: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Unit-test helper: export a tiny MLP and verify PT/ONNX error < 1e-5."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ELU(),
                nn.Linear(hidden, output_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
            return self.net(x)

    model = TinyMLP().eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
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
    samples = [rng.standard_normal((1, input_dim), dtype=np.float32) for _ in range(num_samples)]
    return compare_torch_module_to_onnx(
        module=model,
        onnx_path=onnx_path,
        input_name="obs",
        samples=samples,
    )
