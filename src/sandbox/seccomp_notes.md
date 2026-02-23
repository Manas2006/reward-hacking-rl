# Sandbox notes (seccomp / hardening)

- **Current approach**: Subprocess isolation with `resource.setrlimit` (RLIMIT_AS, RLIMIT_CPU), per-test and total timeouts, and a clean env. No root, no Docker required; works on HPC.
- **Network**: Not disabled at kernel level; we use a minimal env and no network libs in the executed script. For stricter isolation, consider `unshare(CLONE_NEWNET)` (Linux, may require capability) or Apptainer with `--net=none`.
- **seccomp**: Not used here to avoid platform/glibc issues. For stricter syscall filtering, a wrapper that sets seccomp before exec could be added on Linux.
- **Apptainer**: On Lonestar6 you can run the executor inside a minimal Apptainer image with `--contain` and `--net=none` if you need stronger isolation without root.
