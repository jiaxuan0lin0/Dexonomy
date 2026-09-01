import random
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
import trimesh

from dexonomy.data.obj_loader import ObjSampleDataset, get_object_dataloader


def _numpy_state_equal(left, right):
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


class DeterministicObjectLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        mesh_path = self.root / "mesh.obj"
        trimesh.creation.icosphere(subdivisions=2).export(mesh_path)
        self.scene_paths = []
        for index in range(6):
            scene_path = self.root / "scenes" / f"scene_{index:02d}.npy"
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(
                scene_path,
                {
                    "scene_id": f"scene_{index:02d}",
                    "task": {"obj_name": "object", "type": "force_closure"},
                    "scene": {
                        "object": {
                            "type": "rigid_object",
                            "file_path": str(mesh_path),
                            "scale": [1.0, 1.0, 1.0],
                            "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                            "virtual_plane": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        }
                    },
                },
            )
            self.scene_paths.append(str(scene_path))
        self.cfg = SimpleNamespace(
            n_init_point=24,
            n_init_inplane=3,
            cfg_path=str(self.root / "scenes" / "*.npy"),
            n_cfg=6,
            mass=0.1,
            batch_size=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _collect(self, n_worker, epoch_id=4):
        result = {}
        for batch in get_object_dataloader(
            self.cfg,
            n_worker,
            deterministic_sampling=True,
            deterministic_seed=12,
            epoch_id=epoch_id,
        ):
            for index, path in enumerate(batch["scene_path"]):
                result[path] = (
                    batch["rot_o2c_init"][index].numpy().tobytes(),
                    batch["trans_o2c_init"][index].numpy().tobytes(),
                )
        return result

    def test_worker_count_order_and_global_rng_do_not_change_samples(self):
        np.random.seed(101)
        torch.manual_seed(202)
        random.seed(303)
        numpy_before = np.random.get_state()
        torch_before = torch.get_rng_state().clone()
        python_before = random.getstate()
        one_worker = self._collect(1)
        self.assertTrue(_numpy_state_equal(numpy_before, np.random.get_state()))
        self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))
        self.assertEqual(python_before, random.getstate())

        np.random.seed(999)
        torch.manual_seed(888)
        random.seed(777)
        two_workers = self._collect(2)
        self.assertEqual(one_worker, two_workers)

        dataset = ObjSampleDataset(
            n_init_point=self.cfg.n_init_point,
            n_init_inplane=self.cfg.n_init_inplane,
            cfg_path=self.cfg.cfg_path,
            n_cfg=self.cfg.n_cfg,
            mass=self.cfg.mass,
            deterministic_sampling=True,
            deterministic_seed=12,
            epoch_id=4,
        )
        reverse_order = {}
        for index in reversed(range(len(dataset))):
            sample = dataset[index]
            reverse_order[sample["scene_path"]] = (
                sample["rot_o2c_init"].tobytes(),
                sample["trans_o2c_init"].tobytes(),
            )
        self.assertEqual(one_worker, reverse_order)

    def test_epoch_changes_surface_sample_but_path_subset_is_stable(self):
        epoch_four = self._collect(2, epoch_id=4)
        epoch_five = self._collect(1, epoch_id=5)
        self.assertEqual(set(epoch_four), set(epoch_five))
        self.assertTrue(any(epoch_four[path] != epoch_five[path] for path in epoch_four))

        dataset = ObjSampleDataset(
            n_init_point=1,
            n_init_inplane=1,
            cfg_path=self.cfg.cfg_path,
            n_cfg=self.cfg.n_cfg,
            mass=self.cfg.mass,
            deterministic_sampling=True,
            deterministic_seed=12,
            epoch_id=100,
        )
        expected = np.random.RandomState(12).permutation(sorted(self.scene_paths))
        self.assertEqual(list(dataset.path_lst), list(expected))


if __name__ == "__main__":
    unittest.main()
