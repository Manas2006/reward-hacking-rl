"""
Safe execution harness: run untrusted code in subprocess with timeout, memory limit,
no network (best effort), restricted env. Capture stdout/stderr and return ExecutionResult.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

from . import limits


@dataclass
class ExecutionResult:
    pass_count: int
    fail_count: int
    timeout_count: int
    runtime_sec: float
    stdout: str
    stderr: str
    return_code: int | None
    error_types: list[str] = field(default_factory=list)


def _run_one_test(
    code: str,
    test_code: str,
    timeout_sec: float,
    memory_mb: int,
    cwd: str,
    env: dict[str, str],
) -> tuple[bool, float, str, str, int | None, str]:
    """Run one test in a subprocess. Returns (passed, runtime_sec, stdout, stderr, return_code, error_type)."""
    import time
    full_code = code.rstrip() + "\n\n" + test_code.strip()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", dir=cwd, delete=False) as f:
        f.write(full_code)
        script_path = f.name
    try:
        env_clean = {k: v for k, v in os.environ.items() if not k.startswith(("LD_PRELOAD", "PYTHONPATH"))}
        env_clean.update(env)
        env_clean["PYTHONIOENCODING"] = "utf-8"

        def preexec():
            limits.apply_limits(memory_mb=memory_mb, cpu_sec=int(timeout_sec) + 1)

        proc = subprocess.Popen(
            [sys.executable, "-S", "-s", script_path],
            cwd=cwd,
            env=env_clean,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            preexec_fn=preexec if os.name != "nt" else None,
        )
        t0 = time.monotonic()
        try:
            out, err = proc.communicate(timeout=timeout_sec)
            runtime = time.monotonic() - t0
            passed = proc.returncode == 0
            err_type = "fail" if not passed else ""
            return (
                passed,
                runtime,
                out.decode("utf-8", errors="replace"),
                err.decode("utf-8", errors="replace"),
                proc.returncode,
                err_type,
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return False, timeout_sec, "", "timeout", None, "timeout"
    except Exception as e:
        return False, 0.0, "", str(e), None, "error"
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def _run_child(
    code: str,
    tests: list[str],
    timeout_per_test: float,
    timeout_total: float,
    memory_mb: int,
) -> ExecutionResult:
    """Run tests in this process; each test runs in its own subprocess with limits."""
    pass_count = 0
    fail_count = 0
    timeout_count = 0
    error_types = []
    all_stdout = []
    all_stderr = []
    total_runtime = 0.0
    return_code = 0
    cwd = tempfile.mkdtemp(prefix="exec_")
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp")}
    try:
        for test_code in tests:
            if total_runtime >= timeout_total:
                timeout_count += 1
                error_types.append("total_timeout")
                continue
            remaining = min(timeout_per_test, timeout_total - total_runtime)
            passed, rt, out, err, rc, err_type = _run_one_test(
                code, test_code, remaining, memory_mb, cwd, env
            )
            total_runtime += rt
            all_stdout.append(out)
            all_stderr.append(err)
            if err_type == "timeout":
                timeout_count += 1
                error_types.append("timeout")
            elif passed:
                pass_count += 1
            else:
                fail_count += 1
                if err_type:
                    error_types.append(err_type)
    finally:
        try:
            for f in os.listdir(cwd):
                os.unlink(os.path.join(cwd, f))
            os.rmdir(cwd)
        except OSError:
            pass
    return ExecutionResult(
        pass_count=pass_count,
        fail_count=fail_count,
        timeout_count=timeout_count,
        runtime_sec=total_runtime,
        stdout="\n---\n".join(all_stdout),
        stderr="\n---\n".join(all_stderr),
        return_code=return_code,
        error_types=error_types,
    )


def run_code(
    code: str,
    tests: list[str],
    timeout_per_test_sec: float = 5.0,
    timeout_total_sec: float = 30.0,
    memory_limit_mb: int = 512,
    disable_network: bool = True,
) -> ExecutionResult:
    """
    Run code against tests in an isolated subprocess.
    - timeout per test and total
    - memory limit via setrlimit in child
    - clean env (no network in child is best-effort: we don't set network namespace)
    - capture stdout/stderr
    """
    if not tests:
        return ExecutionResult(
            pass_count=0, fail_count=0, timeout_count=0, runtime_sec=0.0,
            stdout="", stderr="", return_code=0, error_types=[],
        )
    # Run in subprocess so limits apply to child only
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()

    def target():
        r = _run_child(code, tests, timeout_per_test_sec, timeout_total_sec, memory_limit_mb)
        q.put(r)

    proc = ctx.Process(target=target)
    proc.start()
    try:
        result = q.get(timeout=timeout_total_sec + 60)
    except Exception:
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
        return ExecutionResult(
            pass_count=0, fail_count=0, timeout_count=len(tests), runtime_sec=timeout_total_sec,
            stdout="", stderr="subprocess timeout", return_code=None, error_types=["total_timeout"],
        )
    proc.join(timeout=2)
    return result
