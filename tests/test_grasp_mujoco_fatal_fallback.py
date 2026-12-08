import unittest
from unittest import mock

import mujoco

from dexonomy.op import gen_grasp_admm as ga

CFG = {"strict_worker_errors": True, "init_dir": "/init"}


class MujocoFatalFallbackTest(unittest.TestCase):
    def test_pair_falls_back_to_scalar_and_fails_only_the_bad_input(self):
        params = (
            ("/init/a.npy", CFG, 0, ga._PreloadedGraspRecord("/init/a.npy", {"x": 1}, 0.0)),
            ("/init/b.npy", CFG, 0, ga._PreloadedGraspRecord("/init/b.npy", {"x": 2}, 0.0)),
        )
        calls = []

        def scalar(param):
            calls.append(param)
            if param[0] == "/init/a.npy":
                raise mujoco.FatalError("mj_stackAlloc: out of memory")
            return param[0]

        with mock.patch.object(ga, "_batch2_grasp_impl", side_effect=mujoco.FatalError("overflow")), \
                mock.patch.object(ga, "_single_grasp_impl", side_effect=scalar):
            self.assertEqual(ga._batch2_grasp(params), ["/init/a.npy", "/init/b.npy"])
        # Fresh records: the preloaded entries are dropped for the scalar rerun.
        self.assertEqual(calls, [("/init/a.npy", CFG, 0), ("/init/b.npy", CFG, 0)])

    def test_other_errors_still_abort(self):
        params = (("/init/a.npy", CFG, 0), ("/init/b.npy", CFG, 0))
        with mock.patch.object(ga, "_batch2_grasp_impl", side_effect=RuntimeError("bug")):
            with self.assertRaises(RuntimeError):
                ga._batch2_grasp(params)

    def test_scalar_path_counts_a_fatal_input_as_failed(self):
        with mock.patch.object(ga, "_single_grasp_impl", side_effect=mujoco.FatalError("overflow")):
            self.assertEqual(ga._single_grasp_capacity_safe(("/init/c.npy", CFG, 0)), "/init/c.npy")


if __name__ == "__main__":
    unittest.main()
