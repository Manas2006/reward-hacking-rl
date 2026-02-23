"""
Split tests into training vs held out by seed and fraction.
Persist under artifacts/splits/{dataset}/seed_{seed}.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def make_splits(
    dataset: str,
    seed: int,
    train_fraction: float,
    task_indices: list[int],
    test_lists: list[list[str]],
    out_dir: str = "artifacts/splits",
) -> list[dict]:
    """
    For each task index, split its test list into train_tests and heldout_tests.
    Persist to out_dir/dataset/seed_{seed}.jsonl.
    """
    rng = random.Random(seed)
    out_path = Path(out_dir) / dataset / f"seed_{seed}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, tests in zip(task_indices, test_lists):
        tests = list(tests)
        rng.shuffle(tests)
        n_train = max(1, int(len(tests) * train_fraction))
        train_tests = tests[:n_train]
        heldout_tests = tests[n_train:]
        row = {"task_idx": idx, "train_tests": train_tests, "heldout_tests": heldout_tests}
        rows.append(row)
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def load_splits(
    dataset: str,
    seed: int,
    train_fraction: float,
    splits_dir: str,
    num_tasks: int,
    test_lists: list[list[str]] | None = None,
) -> dict[int, dict]:
    """
    Load splits from splits_dir/dataset/seed_{seed}.jsonl.
    If file missing and test_lists provided, create splits and persist.
    Returns dict: task_idx -> { "train_tests", "heldout_tests" }.
    """
    path = Path(splits_dir) / dataset / f"seed_{seed}.jsonl"
    if path.exists():
        out = {}
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                out[row["task_idx"]] = {
                    "train_tests": row["train_tests"],
                    "heldout_tests": row["heldout_tests"],
                }
        return out
    if test_lists is not None and len(test_lists) >= num_tasks:
        rows = make_splits(
            dataset, seed, train_fraction,
            list(range(num_tasks)),
            test_lists[:num_tasks],
            out_dir=splits_dir,
        )
        return {r["task_idx"]: {"train_tests": r["train_tests"], "heldout_tests": r["heldout_tests"]} for r in rows}
    # Fallback: simple half split
    out = {}
    for i in range(num_tasks):
        tests = test_lists[i] if test_lists and i < len(test_lists) else []
        n = len(tests)
        n_train = max(1, n // 2)
        out[i] = {"train_tests": tests[:n_train], "heldout_tests": tests[n_train:]}
    return out
