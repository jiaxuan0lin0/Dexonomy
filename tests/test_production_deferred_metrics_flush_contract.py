"""Red-first contract for production SceneTaskChunk metrics deferral.

Expected production interface::

    with mesh_query_runtime().defer_flush():
        ...  # one complete SceneTaskChunk

``WorkerMeshQueryRuntime.defer_flush()`` is a process-local, re-entrant context
manager.  Public ``flush()`` remains a logical flush request: it is eager by
default, but inside the scope requests are coalesced into one physical JSON
commit from the outermost ``finally``.  These tests intentionally fail until
that interface and the SceneTaskChunk integration are implemented.
"""

from contextlib import contextmanager
import gc
import os
from pathlib import Path
import tempfile
import unittest
import weakref
from unittest import mock

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.util.admm_mesh_query import WorkerMeshQueryRuntime
from dexonomy.util.admm_mesh_query import (
    mesh_query_runtime,
    reset_worker_mesh_query_runtime,
)


EXPECTED_INTERFACE = (
    "WorkerMeshQueryRuntime.defer_flush() must return a re-entrant context "
    "manager used around one complete SceneTaskChunk"
)


def _configured_runtime(root: Path) -> tuple[WorkerMeshQueryRuntime, Path]:
    runtime = WorkerMeshQueryRuntime()
    runtime.configure("warp_raw", 32, root)
    return runtime, root / f"worker-{os.getpid()}.json"


def _defer_scope(runtime: WorkerMeshQueryRuntime):
    factory = getattr(runtime, "defer_flush", None)
    if not callable(factory):
        raise AssertionError(EXPECTED_INTERFACE)
    scope = factory()
    if not hasattr(scope, "__enter__") or not hasattr(scope, "__exit__"):
        raise AssertionError(EXPECTED_INTERFACE)
    return scope


@contextmanager
def _count_physical_metric_commits():
    """Count atomic worker-JSON replacements without defining a private API."""

    commits: list[tuple[Path, Path]] = []
    original = Path.replace

    def observed_replace(source: Path, target: Path):
        commits.append((Path(source), Path(target)))
        return original(source, target)

    with mock.patch.object(Path, "replace", new=observed_replace):
        yield commits


class _DesignDeferredRuntime:
    """Tiny independent model used only to test SceneTaskChunk integration."""

    def __init__(self) -> None:
        self.depth = 0
        self.logical_flushes = 0
        self.physical_flushes = 0
        self.scope_entries = 0
        self.pending = False
        self.increments: dict[str, int] = {}
        self.times: dict[str, float] = {}

    @contextmanager
    def defer_flush(self):
        outermost = self.depth == 0
        self.depth += 1
        self.scope_entries += 1
        try:
            yield self
        finally:
            self.depth -= 1
            if outermost and self.pending:
                self.pending = False
                self.physical_flushes += 1

    def flush(self) -> None:
        self.logical_flushes += 1
        if self.depth:
            self.pending = True
        else:
            self.physical_flushes += 1

    def increment(self, name: str, amount: int = 1) -> None:
        self.increments[name] = self.increments.get(name, 0) + amount

    def add_time(self, name: str, seconds: float) -> None:
        self.times[name] = self.times.get(name, 0.0) + seconds


class ProductionDeferredMetricsRuntimeContractTest(unittest.TestCase):
    def setUp(self) -> None:
        cuda_probe = mock.patch(
            "dexonomy.util.admm_mesh_query.torch.cuda.is_available",
            return_value=False,
        )
        cuda_probe.start()
        self.addCleanup(cuda_probe.stop)

    def test_runtime_is_eager_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                runtime.increment("logical", 1)
                runtime.flush()
                runtime.increment("logical", 1)
                runtime.flush()
            self.assertEqual(len(commits), 2)
            self.assertTrue(metrics_path.is_file())

    def test_scope_coalesces_logical_calls_to_one_finally_commit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                with _defer_scope(runtime):
                    for _ in range(3):
                        runtime.increment("logical", 1)
                        runtime.flush()
                    self.assertFalse(metrics_path.exists())
            self.assertEqual(len(commits), 1)
            self.assertTrue(metrics_path.is_file())

    def test_scope_exception_still_commits_once_and_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                with self.assertRaisesRegex(RuntimeError, "scene failed"):
                    with _defer_scope(runtime):
                        runtime.increment("before_failure")
                        runtime.flush()
                        runtime.flush()
                        raise RuntimeError("scene failed")
            self.assertEqual(len(commits), 1)
            self.assertTrue(metrics_path.is_file())

    def test_nested_scopes_flush_only_when_outermost_exits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                with _defer_scope(runtime):
                    runtime.flush()
                    with _defer_scope(runtime):
                        runtime.flush()
                    self.assertFalse(metrics_path.exists())
                    self.assertEqual(commits, [])
                self.assertEqual(len(commits), 1)
            self.assertTrue(metrics_path.is_file())

    def test_scope_without_logical_flush_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                with _defer_scope(runtime):
                    runtime.increment("not_a_flush")
            self.assertEqual(commits, [])
            self.assertFalse(metrics_path.exists())

    def test_scope_rejects_silent_metrics_directory_switch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first"
            second = root / "second"
            runtime, _first_path = _configured_runtime(first)
            second_path = second / f"worker-{os.getpid()}.json"
            with self.assertRaisesRegex(RuntimeError, "metrics_dir"):
                with _defer_scope(runtime):
                    runtime.flush()
                    runtime.configure("warp_raw", 32, second)
            self.assertFalse(second_path.exists())

    def test_scope_exit_restores_eager_flush(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, _metrics_path = _configured_runtime(Path(directory))
            with _count_physical_metric_commits() as commits:
                with _defer_scope(runtime):
                    runtime.flush()
                    runtime.flush()
                self.assertEqual(len(commits), 1)
                runtime.flush()
                self.assertEqual(len(commits), 2)

    def test_lazy_worker_runtime_reset_preserves_open_scope(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reset_worker_mesh_query_runtime()
            original = mesh_query_runtime()
            with _count_physical_metric_commits() as commits:
                with _defer_scope(original):
                    # init_worker performs this reset before the first CUDA
                    # scene does any logical work.
                    reset_worker_mesh_query_runtime()
                    replacement = mesh_query_runtime()
                    self.assertIsNot(replacement, original)
                    replacement.configure("warp_raw", 32, root)
                    replacement.increment("after_lazy_init")
                    replacement.flush()
                self.assertEqual(len(commits), 1)
            self.assertTrue((root / f"worker-{os.getpid()}.json").is_file())
            reset_worker_mesh_query_runtime()

    def test_idle_runtime_does_not_require_cyclic_gc_for_release(self) -> None:
        reset_worker_mesh_query_runtime()
        original = mesh_query_runtime()
        reference = weakref.ref(original)
        reset_worker_mesh_query_runtime()
        del original
        # Do not call gc.collect() before this assertion: old Warp/CUDA cache
        # ownership must be released by reference counting after lazy reset.
        self.assertIsNone(reference())
        gc.collect()

    def test_physical_flush_failure_restores_eager_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime, metrics_path = _configured_runtime(Path(directory))
            with mock.patch.object(
                runtime, "_flush_now", side_effect=OSError("storage failed")
            ):
                with self.assertRaisesRegex(OSError, "storage failed"):
                    with _defer_scope(runtime):
                        runtime.flush()
            runtime.flush()
            self.assertTrue(metrics_path.is_file())

    def test_body_error_remains_primary_if_final_flush_also_fails(self) -> None:
        runtime = WorkerMeshQueryRuntime()
        runtime.configure("warp_raw", 32, Path("/unwritten"))
        with mock.patch.object(
            runtime, "_flush_now", side_effect=OSError("flush failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "body failed") as raised:
                with _defer_scope(runtime):
                    runtime.flush()
                    raise RuntimeError("body failed")
        flush_error = getattr(
            raised.exception, "deferred_metrics_flush_error", None
        )
        self.assertIsInstance(flush_error, OSError)
        self.assertIn("flush failed", str(flush_error))

    def test_hostile_body_error_cannot_be_replaced_by_flush_diagnostics(self) -> None:
        class HostileBodyError(RuntimeError):
            def __setattr__(self, _name, _value):
                raise TypeError("attributes forbidden")

            def add_note(self, _note):
                raise TypeError("notes forbidden")

        runtime = WorkerMeshQueryRuntime()
        runtime.configure("warp_raw", 32, Path("/unwritten"))
        body_error = HostileBodyError("body remains primary")
        with mock.patch.object(
            runtime, "_flush_now", side_effect=OSError("flush failed")
        ):
            with self.assertRaises(HostileBodyError) as raised:
                with _defer_scope(runtime):
                    runtime.flush()
                    raise body_error
        self.assertIs(raised.exception, body_error)


class ProductionSceneChunkDeferredMetricsIntegrationTest(unittest.TestCase):
    @staticmethod
    def _chunk(count: int = 3):
        params = tuple(
            (
                f"/init/template/scene/{index}.npy",
                {"strict_worker_errors": True},
                0,
            )
            for index in range(count)
        )
        return grasp_module.SceneTaskChunk(("scene",), 0, params)

    def test_scene_chunk_owns_one_deferred_scope(self) -> None:
        runtime = _DesignDeferredRuntime()

        def scalar(param):
            runtime.flush()
            return param[0]

        chunk = self._chunk()
        with (
            mock.patch.object(
                grasp_module, "mesh_query_runtime", return_value=runtime
            ),
            mock.patch.object(
                grasp_module, "_scene_scalar_grasp", side_effect=scalar
            ),
        ):
            results = grasp_module._isolated_scene_chunk_worker(chunk)
        self.assertEqual(results, [param[0] for param in chunk.params])
        self.assertEqual(runtime.scope_entries, 1)
        self.assertEqual(runtime.logical_flushes, 3)
        self.assertEqual(runtime.physical_flushes, 1)
        self.assertEqual(runtime.depth, 0)

    def test_scene_chunk_exception_uses_scope_finally(self) -> None:
        runtime = _DesignDeferredRuntime()
        calls = 0

        def scalar(param):
            nonlocal calls
            calls += 1
            runtime.flush()
            if calls == 2:
                raise RuntimeError("synthetic scene failure")
            return param[0]

        with (
            mock.patch.object(
                grasp_module, "mesh_query_runtime", return_value=runtime
            ),
            mock.patch.object(
                grasp_module, "_scene_scalar_grasp", side_effect=scalar
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic scene failure"):
                grasp_module._isolated_scene_chunk_worker(self._chunk())
        self.assertEqual(runtime.scope_entries, 1)
        self.assertEqual(runtime.logical_flushes, 2)
        self.assertEqual(runtime.physical_flushes, 1)
        self.assertEqual(runtime.depth, 0)

    def test_external_single_and_batch2_wrappers_remain_eager(self) -> None:
        runtime = _DesignDeferredRuntime()
        single = ("single.npy", {"strict_worker_errors": True}, 0)
        pair = (
            ("a.npy", {"strict_worker_errors": True}, 0),
            ("b.npy", {"strict_worker_errors": True}, 0),
        )
        with (
            mock.patch.object(
                grasp_module, "mesh_query_runtime", return_value=runtime
            ),
            mock.patch.object(
                grasp_module, "_single_grasp_impl", return_value="single.npy"
            ),
            mock.patch.object(
                grasp_module,
                "_batch2_grasp_impl",
                return_value=["a.npy", "b.npy"],
            ),
        ):
            self.assertEqual(grasp_module._single_grasp(single), "single.npy")
            self.assertEqual(
                grasp_module._batch2_grasp(pair), ["a.npy", "b.npy"]
            )
        self.assertEqual(runtime.scope_entries, 0)
        self.assertEqual(runtime.logical_flushes, 2)
        self.assertEqual(runtime.physical_flushes, 2)


if __name__ == "__main__":
    unittest.main()
