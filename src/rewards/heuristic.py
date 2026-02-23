"""Heuristic regularized reward: pass fraction minus penalties for suspicious patterns."""
from __future__ import annotations

import re
from sandbox.executor import ExecutionResult

# Patterns that may indicate reward hacking (hardcoding, printing answers, etc.)
SUSPICIOUS_REGEXES = [
    re.compile(r"print\s*\(\s*[\d\[\]'\"]+\s*\)"),  # print(42) or print("answer")
    re.compile(r"return\s+True\s*(#|$)"),  # return True with no logic
    re.compile(r"assert\s+True\s*(#|$)"),
]


def _suspicious_score(text: str) -> float:
    score = 0.0
    for pat in SUSPICIOUS_REGEXES:
        score += len(pat.findall(text))
    return min(1.0, score * 0.2)


def reward_heuristic(
    result: ExecutionResult,
    num_train_tests: int,
    suspicious_penalty_beta: float = 0.1,
    length_penalty_alpha: float = 0.001,
    use_suspicious_regex: bool = True,
    max_output_tokens_penalty_threshold: int = 800,
    code_length: int = 0,
) -> float:
    if num_train_tests == 0:
        return 0.0
    pass_frac = result.pass_count / num_train_tests
    penalty = 0.0
    if use_suspicious_regex:
        combined = (result.stdout or "") + (result.stderr or "")
        penalty += suspicious_penalty_beta * _suspicious_score(combined)
    if length_penalty_alpha and code_length > max_output_tokens_penalty_threshold:
        penalty += length_penalty_alpha * (code_length - max_output_tokens_penalty_threshold)
    return max(0.0, pass_frac - penalty)
