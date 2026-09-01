"""CUDA-clean forkserver preload set for the grasp worker startup lab.

This module is deliberately independent of :mod:`dexonomy`.  Importing the
production grasp module currently imports ``dexonomy.util.warp_util``, whose
module body calls ``warp.init()``.  That is valid inside a fresh worker, but it
must never happen in the process that will later fork CUDA workers.

The forkserver imports this module once, before it forks workers.  We preload
only large CPU/Python dependencies which are known not to initialize CUDA and
leave Warp plus all mutable Dexonomy/MuJoCo state to the child.  ``ATTESTATION``
is inherited read-only by each child and lets the gate prove that the server
was single-threaded and CUDA-clean at the fork boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time


THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
NAMESPACE_ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "CUDA_MPS_PIPE_DIRECTORY",
    "CUDA_MPS_LOG_DIRECTORY",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
)


def _thread_count() -> int:
    task_root = "/proc/self/task"
    try:
        return len(os.listdir(task_root))
    except OSError:
        return threading.active_count()


def _environment_snapshot() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in NAMESPACE_ENVIRONMENT}


_started = time.perf_counter()
_bad_threads = {
    name: os.environ.get(name)
    for name in THREAD_ENVIRONMENT
    if os.environ.get(name) != "1"
}
if _bad_threads:
    raise RuntimeError(
        "safe grasp forkserver preload requires single-threaded CPU libraries: "
        f"{_bad_threads}"
    )
if "warp" in sys.modules or any(name.startswith("dexonomy") for name in sys.modules):
    raise RuntimeError("Warp/Dexonomy reached the forkserver before safe preload")

# Keep this list explicit.  Adding a package requires re-running the CUDA-clean
# attestation and the worker-state isolation gate.
import clarabel  # noqa: E402,F401
import hydra  # noqa: E402,F401
import mujoco  # noqa: E402,F401
import numpy  # noqa: E402,F401
import omegaconf  # noqa: E402,F401
import qpsolvers  # noqa: E402,F401
import scipy  # noqa: E402,F401
import scipy.spatial.transform  # noqa: E402,F401
import torch  # noqa: E402
import trimesh  # noqa: E402,F401


if torch.cuda.is_initialized():
    raise RuntimeError("safe grasp forkserver preload initialized Torch CUDA")
if "warp" in sys.modules or any(name.startswith("dexonomy") for name in sys.modules):
    raise RuntimeError("safe dependency preload imported Warp/Dexonomy transitively")
if _thread_count() != 1:
    raise RuntimeError(
        "safe grasp forkserver must be single-threaded at fork time; "
        f"observed {_thread_count()} threads"
    )

_namespace = _environment_snapshot()
ATTESTATION = {
    "schema_version": 1,
    "server_pid": os.getpid(),
    "preload_seconds": time.perf_counter() - _started,
    "thread_count": _thread_count(),
    "python_executable": sys.executable,
    "torch_version": torch.__version__,
    "torch_cuda_initialized": torch.cuda.is_initialized(),
    "warp_imported": "warp" in sys.modules,
    "dexonomy_imported": any(name.startswith("dexonomy") for name in sys.modules),
    "namespace_environment": _namespace,
    "namespace_sha256": hashlib.sha256(
        json.dumps(_namespace, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest(),
    "preloaded_modules": [
        "clarabel",
        "hydra",
        "mujoco",
        "numpy",
        "omegaconf",
        "qpsolvers",
        "scipy",
        "scipy.spatial.transform",
        "torch",
        "trimesh",
    ],
}
