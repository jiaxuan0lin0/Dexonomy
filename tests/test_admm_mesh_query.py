import numpy as np
import torch
import tempfile
import unittest
from pathlib import Path

from dexonomy.util.admm_mesh_query import (
    MESH_QUERY_BACKENDS,
    WorkerMeshQueryRuntime,
    bounded_point_to_triangle,
)
from dexonomy.op.gen_grasp_admm import _lpt_partition_groups


class ADMMMeshQueryTest(unittest.TestCase):
    def test_grouped_schedule_keeps_keys_sticky_and_balanced(self):
        groups = {
            ("mesh_a",): ["a0", "a1", "a2", "a3"],
            ("mesh_b",): ["b0", "b1", "b2"],
            ("mesh_c",): ["c0", "c1"],
            ("mesh_d",): ["d0"],
        }
        workers = _lpt_partition_groups(groups, 3)
        self.assertEqual(sorted(map(len, workers)), [3, 3, 4])
        for values in groups.values():
            owners = [index for index, worker in enumerate(workers) if set(values) & set(worker)]
            self.assertEqual(len(owners), 1)

    def test_bounded_point_to_triangle_inside_and_edges(self):
        triangles = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ],
            dtype=torch.float64,
        )
        points = torch.tensor(
            [[0.25, 0.25, 2.0], [2.0, 0.25, 0.0]], dtype=torch.float64
        )
        closest, distance = bounded_point_to_triangle(points, triangles)
        np.testing.assert_allclose(
            closest.numpy(),
            [[0.25, 0.25, 0.0], [1.0, 0.0, 0.0]],
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            distance.numpy(), [2.0, np.sqrt(1.0625)], atol=1.0e-14
        )

    def test_runtime_rejects_unknown_backend_and_unbounded_cache(self):
        runtime = WorkerMeshQueryRuntime()
        with tempfile.TemporaryDirectory() as directory:
            metrics_dir = Path(directory)
            for backend in MESH_QUERY_BACKENDS:
                runtime.configure(backend, 32, metrics_dir)

            with self.assertRaisesRegex(ValueError, "Unknown mesh_query_backend"):
                runtime.configure("unknown", 32, metrics_dir)
            with self.assertRaisesRegex(ValueError, "mesh_cache_size"):
                runtime.configure("warp_raw", 0, metrics_dir)


if __name__ == "__main__":
    unittest.main()
