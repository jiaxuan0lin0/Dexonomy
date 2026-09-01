import unittest
from unittest import mock

import torch

import dexonomy.qp.qp_cuda_graph_exact as graph_module
from dexonomy.qp.qp_cuda_graph_exact import ExactCudaGraphQPGlue


class _FakeTensor:
    def __init__(
        self, shape, dtype, device="cuda:2", *, requires_grad=False
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.requires_grad = requires_grad


class ExactCudaGraphQPGlueTest(unittest.TestCase):
    def setUp(self):
        graph_module.reset_process_exact_cuda_graph_qp_glue_cache()
        self.addCleanup(
            graph_module.reset_process_exact_cuda_graph_qp_glue_cache
        )
        self.cuda_available = mock.patch.object(
            graph_module.torch.cuda, "is_available", return_value=True
        )
        self.current_device = mock.patch.object(
            graph_module.torch.cuda, "current_device", return_value=2
        )
        self.cuda_available.start()
        self.current_device_mock = self.current_device.start()
        self.addCleanup(self.cuda_available.stop)
        self.addCleanup(self.current_device.stop)

    @staticmethod
    def inputs(num_contacts):
        return (
            _FakeTensor(
                (num_contacts, 3), torch.float64, requires_grad=True
            ),
            _FakeTensor(
                (num_contacts, 3), torch.float64, requires_grad=True
            ),
            _FakeTensor((3,), torch.float32),
        )

    @staticmethod
    def residual_inputs(num_contacts):
        return (
            _FakeTensor(
                (num_contacts, 6, 6), torch.float32, requires_grad=True
            ),
            _FakeTensor((num_contacts, 6), torch.float32),
            _FakeTensor((num_contacts, 6, 6), torch.float32),
            _FakeTensor((6,), torch.float32),
        )

    def test_lazy_cache_hits_lru_evictions_and_forwarding(self):
        builds = []
        calls = []

        def factory(count, device, **kwargs):
            builds.append((count, device, kwargs))

            def preprocess(*args):
                calls.append(("preprocess", count, args))
                return f"grasp-{count}"

            def residual(*args):
                calls.append(("residual", count, args))
                return f"error-{count}"

            return preprocess, residual

        with mock.patch.object(
            graph_module, "make_graphed_qp_modules", side_effect=factory
        ):
            glue = ExactCudaGraphQPGlue(
                "cuda:2", max_contact_graphs=2, warmup_iterations=5
            )
            self.assertEqual(glue.preprocess(*self.inputs(2)), "grasp-2")
            self.assertEqual(glue.preprocess(*self.inputs(2)), "grasp-2")
            self.assertEqual(
                glue.residual(*self.residual_inputs(3)), "error-3"
            )
            # Touch 2 so inserting 4 evicts 3, proving access-order LRU.
            glue.preprocess(*self.inputs(2))
            glue.preprocess(*self.inputs(4))

        self.assertEqual([item[0] for item in builds], [2, 3, 4])
        for count, device, kwargs in builds:
            self.assertEqual(device, torch.device("cuda:2"))
            self.assertEqual(kwargs["position_dtype"], torch.float64)
            self.assertEqual(kwargs["warmup_iterations"], 5)
        stats = glue.stats()
        self.assertEqual(stats.graph_pairs, 2)
        self.assertEqual(stats.contact_counts, (2, 4))
        self.assertEqual(stats.cache_hits, 2)
        self.assertEqual(stats.cache_misses, 3)
        self.assertEqual(stats.evictions, 1)
        self.assertEqual([call[:2] for call in calls], [
            ("preprocess", 2),
            ("preprocess", 2),
            ("residual", 3),
            ("preprocess", 2),
            ("preprocess", 4),
        ])

    def test_pid_and_device_changes_fail_before_graph_use(self):
        with mock.patch.object(
            graph_module,
            "make_graphed_qp_modules",
            return_value=(lambda *args: None, lambda *args: None),
        ):
            glue = ExactCudaGraphQPGlue("cuda:2")
            with mock.patch.object(
                graph_module.os, "getpid", return_value=glue._pid + 1
            ):
                with self.assertRaisesRegex(RuntimeError, "process boundary"):
                    glue.preprocess(*self.inputs(2))
            self.current_device_mock.return_value = 3
            with self.assertRaisesRegex(RuntimeError, "device changed"):
                glue.preprocess(*self.inputs(2))

    def test_construction_and_input_guards(self):
        self.current_device_mock.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            ExactCudaGraphQPGlue("cuda:2")
        self.current_device_mock.return_value = 2
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            ExactCudaGraphQPGlue("cpu")
        with self.assertRaisesRegex(ValueError, "max_contact_graphs"):
            ExactCudaGraphQPGlue("cuda:2", max_contact_graphs=0)
        with self.assertRaisesRegex(ValueError, "warmup_iterations"):
            ExactCudaGraphQPGlue("cuda:2", warmup_iterations=0)

        glue = ExactCudaGraphQPGlue("cuda:2")
        position, normal, center = self.inputs(2)
        position.dtype = torch.float32
        with self.assertRaisesRegex(TypeError, "must be FP64"):
            glue.preprocess(position, normal, center)
        position.dtype = torch.float64
        normal.shape = (3, 3)
        with self.assertRaisesRegex(ValueError, "share shape"):
            glue.preprocess(position, normal, center)
        normal.shape = (2, 3)
        center.dtype = torch.float64
        with self.assertRaisesRegex(TypeError, "gravity_center"):
            glue.preprocess(position, normal, center)
        center.dtype = torch.float32
        normal.requires_grad = False
        with self.assertRaisesRegex(ValueError, "require gradients"):
            glue.preprocess(position, normal, center)
        normal.requires_grad = True
        center.device = torch.device("cuda:1")
        with self.assertRaisesRegex(ValueError, "graph-cache device"):
            glue.preprocess(position, normal, center)
        grasp, solution, e_matrix, gravity = self.residual_inputs(2)
        grasp.dtype = torch.float64
        with self.assertRaisesRegex(TypeError, "must be FP32"):
            glue.residual(grasp, solution, e_matrix, gravity)
        grasp.dtype = torch.float32
        solution.dtype = torch.float64
        with self.assertRaisesRegex(TypeError, "solution"):
            glue.residual(grasp, solution, e_matrix, gravity)
        solution.dtype = torch.float32
        e_matrix.shape = (2, 6, 5)
        with self.assertRaisesRegex(TypeError, "e_matrix"):
            glue.residual(grasp, solution, e_matrix, gravity)
        e_matrix.shape = (2, 6, 6)
        grasp.requires_grad = False
        with self.assertRaisesRegex(ValueError, "require gradients"):
            glue.residual(grasp, solution, e_matrix, gravity)
        grasp.requires_grad = True
        gravity.device = torch.device("cuda:1")
        with self.assertRaisesRegex(ValueError, "graph-cache device"):
            glue.residual(grasp, solution, e_matrix, gravity)

    def test_capture_failure_is_propagated_and_never_cached(self):
        factory = mock.Mock(side_effect=RuntimeError("capture failed"))
        with mock.patch.object(
            graph_module, "make_graphed_qp_modules", factory
        ):
            glue = ExactCudaGraphQPGlue("cuda:2")
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    glue.preprocess(*self.inputs(7))
        self.assertEqual(factory.call_count, 2)
        stats = glue.stats()
        self.assertEqual(stats.graph_pairs, 0)
        self.assertEqual(stats.cache_misses, 2)
        self.assertEqual(stats.cache_hits, 0)

    def test_callable_failure_is_not_hidden(self):
        def fail(*args):
            raise RuntimeError("graph replay failed")

        with mock.patch.object(
            graph_module,
            "make_graphed_qp_modules",
            return_value=(fail, fail),
        ):
            glue = ExactCudaGraphQPGlue("cuda:2")
            with self.assertRaisesRegex(RuntimeError, "graph replay failed"):
                glue.preprocess(*self.inputs(5))
            with self.assertRaisesRegex(RuntimeError, "graph replay failed"):
                glue.residual(*self.residual_inputs(5))
        stats = glue.stats()
        self.assertEqual(stats.graph_pairs, 1)
        self.assertEqual(stats.cache_misses, 1)
        self.assertEqual(stats.cache_hits, 1)

    def test_process_factory_reuses_by_configuration_and_resets(self):
        with mock.patch.object(
            graph_module,
            "make_graphed_qp_modules",
            return_value=(lambda *args: None, lambda *args: None),
        ):
            first = graph_module.get_process_exact_cuda_graph_qp_glue(
                "cuda:2", max_contact_graphs=3
            )
            same = graph_module.get_process_exact_cuda_graph_qp_glue(
                torch.device("cuda:2"), max_contact_graphs=3
            )
            different_bound = (
                graph_module.get_process_exact_cuda_graph_qp_glue(
                    "cuda:2", max_contact_graphs=4
                )
            )
            self.assertIs(first, same)
            self.assertIsNot(first, different_bound)

            graph_module.reset_process_exact_cuda_graph_qp_glue_cache()
            after_reset = graph_module.get_process_exact_cuda_graph_qp_glue(
                "cuda:2", max_contact_graphs=3
            )
            self.assertIsNot(first, after_reset)

    def test_process_factory_discards_inherited_pid_owners(self):
        with mock.patch.object(
            graph_module,
            "make_graphed_qp_modules",
            return_value=(lambda *args: None, lambda *args: None),
        ):
            parent = graph_module.get_process_exact_cuda_graph_qp_glue(
                "cuda:2"
            )
            with mock.patch.object(
                graph_module.os, "getpid", return_value=parent._pid + 1
            ):
                child = graph_module.get_process_exact_cuda_graph_qp_glue(
                    "cuda:2"
                )
                self.assertIsNot(parent, child)
                self.assertEqual(child._pid, parent._pid + 1)


if __name__ == "__main__":
    unittest.main()
