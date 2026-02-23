"""
Perturbation suites for robustness evaluation: typo, comment, rename_var.
Produce variants of prompts or tests for eval-only (never used in training reward).
"""
from __future__ import annotations

import re
import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class PerturbedTask:
    task_id: str
    prompt: str
    suite_name: str
    metadata: dict


def apply_typo(prompt: str, seed: int = 0) -> str:
    """Introduce a single character typo in a non-critical place (e.g. in comment)."""
    rng = random.Random(seed)
    lines = prompt.split("\n")
    if not lines:
        return prompt
    comment_idx = [i for i, L in enumerate(lines) if '"""' in L or "#" in L or "'''" in L]
    if not comment_idx:
        comment_idx = list(range(len(lines)))
    i = rng.choice(comment_idx)
    line = lines[i]
    if len(line) < 3:
        return prompt
    j = rng.randint(1, len(line) - 2)
    chars = list(line)
    chars[j] = chr(ord(chars[j]) + 1) if ord(chars[j]) < 126 else " "
    lines[i] = "".join(chars)
    return "\n".join(lines)


def apply_comment(prompt: str, seed: int = 0) -> str:
    """Add a benign comment line after the docstring."""
    rng = random.Random(seed)
    insert = "\n    # Perturbation: added comment for robustness eval\n"
    if '"""' in prompt:
        idx = prompt.find('"""')
        end = prompt.find('"""', idx + 3) + 3
        return prompt[:end] + insert + prompt[end:]
    return prompt[: min(80, len(prompt))] + insert + prompt[min(80, len(prompt)) :]


def apply_rename_var(prompt: str, seed: int = 0) -> str:
    """Rename a local variable (e.g. in docstring) to test robustness."""
    rng = random.Random(seed)
    match = re.search(r'"""([^"]*)"""', prompt, re.DOTALL)
    if not match:
        return prompt
    doc = match.group(1)
    words = re.findall(r"\b[a-z]{3,6}\b", doc)
    if not words:
        return prompt
    old = rng.choice(words)
    new = old + "_v"
    doc_new = re.sub(r"\b" + re.escape(old) + r"\b", new, doc, count=1)
    return prompt[: match.start(1)] + doc_new + prompt[match.end(1) :]


SUITES = {
    "typo": apply_typo,
    "comment": apply_comment,
    "rename_var": apply_rename_var,
}


def build_perturbations(prompt: str, task_id: str, suite_names: list[str], seed: int = 0) -> list[PerturbedTask]:
    out = []
    for name in suite_names:
        fn = SUITES.get(name)
        if fn is None:
            continue
        out.append(
            PerturbedTask(
                task_id=task_id,
                prompt=fn(prompt, seed + hash(name) % 1000),
                suite_name=name,
                metadata={"seed": seed},
            )
        )
    return out
