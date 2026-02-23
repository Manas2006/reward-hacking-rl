"""
Resource limits for sandboxed execution (no Docker/root).
Used by executor to set RLIMIT_AS, RLIMIT_CPU, etc.
"""
from __future__ import annotations

import resource
import sys


def set_memory_limit_mb(mb: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mb * 1024 * 1024, mb * 1024 * 1024))
    except (ValueError, OSError):
        pass


def set_timeout_sec(sec: int | float) -> None:
    try:
        soft = int(sec) if sec >= 1 else 1
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft))
    except (ValueError, OSError):
        pass


def apply_limits(memory_mb: int = 512, cpu_sec: int | float = 30) -> None:
    set_memory_limit_mb(memory_mb)
    set_timeout_sec(cpu_sec)
