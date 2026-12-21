"""Algorithm adapter package. Importing this module stays CPU-safe."""

from orbit_engine_mjlab.algorithms.registry import (
    DISTILLATION_ALGORITHM_KIND,
    IMPLEMENTED_ALGORITHM_KINDS,
    PPO_ALGORITHM_KIND,
    REGISTERED_ALGORITHM_KINDS,
    get_adapter,
    get_adapter_for_payload,
    resolve_algorithm_kind,
)

__all__ = [
    "DISTILLATION_ALGORITHM_KIND",
    "IMPLEMENTED_ALGORITHM_KINDS",
    "PPO_ALGORITHM_KIND",
    "REGISTERED_ALGORITHM_KINDS",
    "get_adapter",
    "get_adapter_for_payload",
    "resolve_algorithm_kind",
]
