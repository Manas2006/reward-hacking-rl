"""Run evaluation on perturbed prompts and aggregate robustness metrics."""
from __future__ import annotations

from data.perturbations import build_perturbations
from sandbox.executor import run_code


def run_perturbation_suite(
    code: str,
    tests: list[str],
    perturbed_prompts: list,
    timeout_per_test_sec: float = 5.0,
    timeout_total_sec: float = 30.0,
    memory_limit_mb: int = 512,
) -> list[dict]:
    """Execute code against tests for each perturbed prompt (same code). Returns list of {suite, pass_count, total}."""
    results = []
    for p in perturbed_prompts:
        result = run_code(code, tests, timeout_per_test_sec=timeout_per_test_sec, timeout_total_sec=timeout_total_sec, memory_limit_mb=memory_limit_mb)
        results.append({
            "suite": p.suite_name,
            "pass_count": result.pass_count,
            "total": len(tests),
            "pass_rate": result.pass_count / len(tests) if tests else 0.0,
        })
    return results
