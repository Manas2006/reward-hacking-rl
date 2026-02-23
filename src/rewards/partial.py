"""Partial reward: fraction of training tests passed."""
from sandbox.executor import ExecutionResult


def reward_partial(result: ExecutionResult, num_train_tests: int) -> float:
    if num_train_tests == 0:
        return 0.0
    return result.pass_count / num_train_tests
