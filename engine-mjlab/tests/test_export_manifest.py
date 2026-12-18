"""Unit tests for policy export manifest observation dimension resolution (ORW-34).

Runs in both CPU-only CI (no torch/tensordict) and the full GPU engine venv.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import pytest

from orbit_engine_mjlab.export_policy import _resolve_obs_dim


class _FakeTensorDict(Mapping[str, np.ndarray]):
    """Mimics tensordict.TensorDict: Mapping (not dict) with batch-only .shape."""

    def __init__(self, data: dict[str, np.ndarray], *, batch_size: tuple[int, ...] = (1,)) -> None:
        self._data = data
        self.shape = batch_size

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_resolve_obs_dim_handles_non_dict_mapping_with_batch_shape() -> None:
    obs = _FakeTensorDict(
        {
            "critic": np.zeros((1, 60), dtype=np.float32),
            "actor": np.zeros((1, 54), dtype=np.float32),
        },
        batch_size=(1,),
    )
    assert not isinstance(obs, dict)
    assert obs.shape == (1,)
    assert _resolve_obs_dim(obs) == 54
    assert _resolve_obs_dim(obs, onnx_input_shape=[1, 54]) == 54
    assert _resolve_obs_dim(obs, onnx_input_shape=["batch", 54]) == 54


def test_resolve_obs_dim_handles_dict_and_raw_arrays() -> None:
    assert _resolve_obs_dim({"critic": np.zeros((1, 20)), "actor": np.zeros((1, 12))}) == 12
    assert _resolve_obs_dim({"policy": np.zeros((1, 9))}, onnx_input_shape=[1, 9]) == 9
    assert _resolve_obs_dim(np.zeros((1, 3, 6)), onnx_input_shape=[1, 3, 6]) == 18
    assert _resolve_obs_dim(np.zeros((7,)), onnx_input_shape=[7]) == 7


def test_resolve_obs_dim_rejects_onnx_mismatch_and_invalid_inputs() -> None:
    obs = _FakeTensorDict({"actor": np.zeros((1, 54), dtype=np.float32)}, batch_size=(1,))
    with pytest.raises(RuntimeError, match="observation_dim mismatch"):
        _resolve_obs_dim(obs, onnx_input_shape=[1, 1])
    with pytest.raises(RuntimeError, match="unable to extract observation tensor"):
        _resolve_obs_dim({})
    with pytest.raises(RuntimeError, match="cannot determine static ONNX input dimension"):
        _resolve_obs_dim(obs, onnx_input_shape=["batch", "dyn"])


def test_resolve_obs_dim_with_real_tensordict() -> None:
    torch = pytest.importorskip("torch")
    tensordict = pytest.importorskip("tensordict")

    td = tensordict.TensorDict(
        {
            "critic": torch.zeros((1, 60), dtype=torch.float32),
            "actor": torch.zeros((1, 54), dtype=torch.float32),
        },
        batch_size=[1],
    )
    assert not isinstance(td, dict)
    assert td.shape == torch.Size([1])
    assert _resolve_obs_dim(td, onnx_input_shape=[1, 54]) == 54
    with pytest.raises(RuntimeError, match="observation_dim mismatch"):
        _resolve_obs_dim(td, onnx_input_shape=[1, 1])
