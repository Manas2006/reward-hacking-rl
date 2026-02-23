"""Runtime regularized reward: pass fraction minus penalty for runtime/timeouts."""
from sandbox.executor import ExecutionResult


def reward_runtime(
    result: ExecutionResult,
    num_train_tests: int,
    timeout_penalty: float = 0.5,
    max_runtime_sec: float = 60.0,
    runtime_penalty_gamma: float = 0.01,
) -> float:
    if num_train_tests == 0:
        return 0.0
    pass_frac = result.pass_count / num_train_tests
    penalty = 0.0
    penalty += result.timeout_count * timeout_penalty
    if result.runtime_sec > max_runtime_sec:
        penalty += (result.runtime_sec - max_runtime_sec) * runtime_penalty_gamma
    return max(0.0, pass_frac - penalty)
