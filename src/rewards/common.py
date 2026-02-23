"""
Common reward interface: dispatch by config reward_type and return float.
"""
from __future__ import annotations

from sandbox.executor import ExecutionResult

from . import binary
from . import partial
from . import runtime
from . import heuristic


def compute_reward(
    result: ExecutionResult,
    reward_type: str,
    num_train_tests: int,
    **kwargs,
) -> float:
    if num_train_tests == 0:
        return 0.0
    if reward_type == "binary":
        return binary.reward_binary(result, num_train_tests)
    if reward_type == "partial":
        return partial.reward_partial(result, num_train_tests)
    if reward_type == "runtime":
        return runtime.reward_runtime(result, num_train_tests, **kwargs)
    if reward_type == "heuristic":
        return heuristic.reward_heuristic(result, num_train_tests, **kwargs)
    return partial.reward_partial(result, num_train_tests)
