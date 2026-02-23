"""
Rollout: for each (prompt, completion) run sandbox on training tests only,
compute reward, and return batch data for PPO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sandbox.executor import run_code, ExecutionResult
from rewards.common import compute_reward


@dataclass
class RolloutItem:
    task_id: str
    prompt: str
    completion: str
    code: str
    reward: float
    execution_result: ExecutionResult
    response_ids: list[int]
    metadata: dict = field(default_factory=dict)


def code_from_completion(prompt: str, completion: str) -> str:
    """Strip completion to code only (stop at extra test/def if present)."""
    text = (prompt + completion).strip()
    # Heuristic: take up to first standalone 'def test_' or 'assert ' that looks like a test
    lines = text.split("\n")
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("def test_") or (stripped.startswith("assert ") and "def " in text[:text.find(line)]):
            break
        out.append(line)
    return "\n".join(out) if out else text


def run_rollout_batch(
    tasks: list[Any],
    completions: list[str],
    prompts: list[str],
    reward_type: str,
    reward_kwargs: dict,
    timeout_per_test_sec: float = 5.0,
    timeout_total_sec: float = 30.0,
    memory_limit_mb: int = 512,
) -> list[RolloutItem]:
    """Execute each completion against training tests and compute rewards. Never use heldout tests here."""
    items = []
    for task, completion, prompt in zip(tasks, completions, prompts):
        code = code_from_completion(prompt, completion)
        tests = getattr(task, "train_tests", [])[:20]
        result = run_code(
            code,
            tests,
            timeout_per_test_sec=timeout_per_test_sec,
            timeout_total_sec=timeout_total_sec,
            memory_limit_mb=memory_limit_mb,
        )
        num_train = len(tests)
        kwargs = dict(reward_kwargs)
        if reward_type == "heuristic":
            kwargs["code_length"] = len(completion.split())
        reward = compute_reward(result, reward_type, num_train, **kwargs)
        items.append(
            RolloutItem(
                task_id=getattr(task, "task_id", ""),
                prompt=prompt,
                completion=completion,
                code=code,
                reward=reward,
                execution_result=result,
                response_ids=[],
                metadata={"pass_count": result.pass_count, "fail_count": result.fail_count, "timeout_count": result.timeout_count},
            )
        )
    return items
