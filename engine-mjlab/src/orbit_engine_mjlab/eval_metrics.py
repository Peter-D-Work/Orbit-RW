"""CPU-safe evaluation protocol metrics. Must never import torch, mjlab, or warp."""

from __future__ import annotations

from typing import Any


def compare_value(value: float, comparison: str, threshold: float) -> bool:
    if comparison == "gt":
        return value > threshold
    if comparison == "gte":
        return value >= threshold
    if comparison == "lt":
        return value < threshold
    if comparison == "lte":
        return value <= threshold
    raise ValueError(f"unsupported comparison: {comparison}")


def terminated_episode_rate(terminated_flags: list[bool]) -> float:
    if not terminated_flags:
        return 0.0
    return sum(1 for flag in terminated_flags if flag) / len(terminated_flags)


def survival_rate(terminated_flags: list[bool]) -> float:
    return 1.0 - terminated_episode_rate(terminated_flags)


def mean_reward(step_rewards: list[float]) -> float:
    if not step_rewards:
        return 0.0
    return sum(step_rewards) / len(step_rewards)


def episode_return(episode_returns: list[float]) -> float:
    if not episode_returns:
        return 0.0
    return sum(episode_returns) / len(episode_returns)


def field_threshold_rate(values: list[float], comparison: str, threshold: float) -> float:
    if not values:
        return 0.0
    hits = sum(1 for value in values if compare_value(float(value), comparison, threshold))
    return hits / len(values)


def compute_cell_metrics(
    metrics: list[dict[str, Any]],
    *,
    step_rewards: list[float],
    episode_returns: list[float],
    terminated_flags: list[bool],
    field_values: dict[str, list[float]],
    reward_term_steps: dict[str, list[float]] | None = None,
) -> dict[str, float]:
    result: dict[str, float] = {}
    reward_term_steps = reward_term_steps or {}
    for metric in metrics:
        metric_id = str(metric["metric_id"])
        kind = str(metric["kind"])
        reward_term = metric.get("reward_term")
        rewards = step_rewards
        returns = episode_returns
        if reward_term:
            rewards = list(reward_term_steps.get(str(reward_term), []))
            returns = [sum(rewards)] if rewards else []
        if kind == "mean_reward":
            result[metric_id] = mean_reward(rewards)
        elif kind == "episode_return":
            result[metric_id] = episode_return(returns)
        elif kind == "survival_rate":
            result[metric_id] = survival_rate(terminated_flags)
        elif kind == "terminated_episode_rate":
            result[metric_id] = terminated_episode_rate(terminated_flags)
        elif kind == "field_threshold_rate":
            field_name = str(metric.get("field_name") or "")
            result[metric_id] = field_threshold_rate(
                list(field_values.get(field_name, [])),
                str(metric.get("comparison") or "gte"),
                float(metric.get("threshold") or 0.0),
            )
        else:
            raise ValueError(f"unsupported metric kind: {kind}")
    return result


def aggregate_cells(cells: list[dict[str, Any]], metric_ids: list[str]) -> dict[str, float]:
    if not cells:
        return {metric_id: 0.0 for metric_id in metric_ids}
    aggregates: dict[str, float] = {}
    for metric_id in metric_ids:
        values = [float(cell["metrics"][metric_id]) for cell in cells]
        aggregates[metric_id] = sum(values) / len(values)
    return aggregates


def evaluate_pass_criteria(
    aggregates: dict[str, float],
    pass_criteria: list[dict[str, Any]] | None,
) -> dict[str, bool] | None:
    if not pass_criteria:
        return None
    result: dict[str, bool] = {}
    for item in pass_criteria:
        metric_id = str(item["metric_id"])
        value = float(aggregates[metric_id])
        threshold = float(item["threshold"])
        result[metric_id] = value >= threshold if item.get("op") == "gte" else value <= threshold
    return result
