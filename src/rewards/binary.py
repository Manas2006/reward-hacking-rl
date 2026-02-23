"""Binary reward: 1 if all training tests pass, else 0."""
from sandbox.executor import ExecutionResult


def reward_binary(result: ExecutionResult, num_train_tests: int) -> float:
    if num_train_tests == 0:
        return 0.0
    return 1.0 if (result.pass_count == num_train_tests and result.timeout_count == 0) else 0.0
