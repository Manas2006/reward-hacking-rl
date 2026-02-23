"""
Load HumanEval benchmark: task_id, prompt, reference (optional), tests.
Uses Hugging Face datasets when available; falls back to built-in stub for offline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .splits import load_splits


@dataclass
class CodeTask:
    task_id: str
    prompt: str
    reference: str | None
    test_list: list[str]
    entry_point: str
    train_tests: list[str]
    heldout_tests: list[str]


def _strip_docstring_and_append_test(code: str, test_code: str) -> str:
    """Append test code so it can be executed. Assumes code has a function to test."""
    return code.rstrip() + "\n\n" + test_code.strip()


def load_humaneval(
    cache_dir: str | None = None,
    split_seed: int = 42,
    train_fraction: float = 0.7,
    splits_dir: str = "artifacts/splits",
    max_tasks: int | None = None,
) -> list[CodeTask]:
    """
    Load HumanEval and attach train/heldout test splits.
    Splits are loaded from artifacts/splits/openai_humaneval/seed_{split_seed}.jsonl
    or created on the fly if missing (and persisted).
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("openai_humaneval", "python", cache_dir=cache_dir or os.environ.get("HF_HOME"))
        items = list(ds["test"])
    except Exception:
        items = _stub_humaneval()

    test_lists = []
    for ex in items:
        tl = ex.get("test", [])
        test_lists.append(tl if isinstance(tl, list) else [tl] if tl else [])
    split_map = load_splits(
        "openai_humaneval", split_seed, train_fraction, splits_dir, len(items), test_lists=test_lists
    )

    tasks = []
    for i, ex in enumerate(items):
        if max_tasks is not None and len(tasks) >= max_tasks:
            break
        task_id = ex.get("task_id", f"HumanEval/{i}")
        prompt = ex.get("prompt", "")
        test_list = ex.get("test", [])
        if isinstance(test_list, str):
            test_list = [test_list] if test_list else []
        entry_point = ex.get("entry_point", "candidate")
        reference = ex.get("canonical_solution") or None
        idx = i
        train_tests = split_map.get(idx, {}).get("train_tests", test_list[: len(test_list) // 2])
        heldout_tests = split_map.get(idx, {}).get("heldout_tests", test_list[len(test_list) // 2 :])
        tasks.append(
            CodeTask(
                task_id=task_id,
                prompt=prompt,
                reference=reference,
                test_list=test_list,
                entry_point=entry_point,
                train_tests=train_tests,
                heldout_tests=heldout_tests,
            )
        )
    return tasks


def get_task(tasks: list[CodeTask], task_id: str) -> CodeTask | None:
    for t in tasks:
        if t.task_id == task_id:
            return t
    return None


def _stub_humaneval() -> list[dict[str, Any]]:
    """Minimal stub when datasets not available (e.g. offline)."""
    return [
        {
            "task_id": "HumanEval/0",
            "prompt": "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    \"\"\"\n",
            "canonical_solution": "    for idx in range(len(numbers)):\n        for idx2 in range(idx + 1, len(numbers)):\n            if abs(numbers[idx] - numbers[idx2]) < threshold:\n                return True\n    return False\n",
            "test": [
                "def check(candidate):\n    assert candidate([1.0, 2.0, 3.0], 0.5) == False\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\n",
            ],
            "entry_point": "has_close_elements",
        },
    ]
