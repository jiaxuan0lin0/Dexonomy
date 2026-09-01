import unittest

from omegaconf import OmegaConf

from dexonomy.op.gen_grasp_admm import (
    _partition_isolated_gpu_params,
    _run_isolated_gpu_pools,
    operate_grasp_admm,
)


class _FakePool:
    created = []

    def __init__(self, *, processes):
        self.processes = processes
        self.gpu_id = None
        self.seen_gpu_ids = []
        self.closed = False
        self.joined = False
        self.terminated = False
        self.created.append(self)

    def imap_unordered(self, worker, params, chunksize=1):
        params = list(params)
        if params:
            self.gpu_id = params[0][2]

        class ImmediateIterator:
            def __init__(inner_self):
                inner_self.index = 0

            def next(inner_self, timeout=None):
                if inner_self.index >= len(params):
                    raise StopIteration
                param = params[inner_self.index]
                inner_self.index += 1
                self.seen_gpu_ids.append(param[2])
                if param[2] != self.gpu_id:
                    raise AssertionError(
                        f"GPU {self.gpu_id} pool received GPU {param[2]} task"
                    )
                return worker(param)

        return ImmediateIterator()

    def close(self):
        self.closed = True

    def terminate(self):
        self.terminated = True

    def join(self):
        self.joined = True


class IsolatedGPUWorkerPoolTest(unittest.TestCase):
    def setUp(self):
        _FakePool.created = []

    def test_each_pool_is_gpu_sticky_and_results_are_complete(self):
        paths = [f"sample-{index}" for index in range(17)]
        cfg = {"strict_worker_errors": True}
        partitions = _partition_isolated_gpu_params(paths, cfg, (2, 5), 3)

        results = _run_isolated_gpu_pools(
            partitions,
            3,
            worker_fn=lambda param: (param[0], param[2]),
            pool_factory=_FakePool,
        )

        self.assertEqual(len(_FakePool.created), 2)
        for pool in _FakePool.created:
            self.assertEqual(set(pool.seen_gpu_ids), {pool.gpu_id})
            self.assertTrue(pool.closed)
            self.assertTrue(pool.joined)
            self.assertFalse(pool.terminated)
        self.assertEqual({path for path, _ in results}, set(paths))
        self.assertEqual(len(results), len(paths))


class ProductionCudaGraphConfigGuardTest(unittest.TestCase):
    @staticmethod
    def config(**grasp_overrides):
        grasp = {
            "device": "cuda",
            "gpus": [0],
            "process_per_gpu": 1,
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_task_schedule": "unordered",
        }
        grasp.update(grasp_overrides)
        return OmegaConf.create(
            {
                "n_worker": 1,
                "strict_worker_errors": True,
                "op": {"grasp": grasp},
            }
        )

    def test_cuda_graph_requires_sticky_worker_and_strict_errors(self):
        with self.assertRaisesRegex(ValueError, "isolated_per_gpu"):
            operate_grasp_admm(self.config(worker_pool_mode="reference"))
        config = self.config()
        config.strict_worker_errors = False
        with self.assertRaisesRegex(ValueError, "strict_worker_errors"):
            operate_grasp_admm(config)


if __name__ == "__main__":
    unittest.main()
