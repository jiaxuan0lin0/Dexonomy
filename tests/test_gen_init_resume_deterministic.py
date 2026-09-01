import hashlib
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf
import torch

from dexonomy.op import gen_init


class _FakeCollisionEnv:
    def __init__(self, device):
        self.device = device

    def load(self, plane, meshes):
        return None


class _FakeTemplateLoader:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def get_batched_data(self, data_size, device, sample_key=None):
        return {
            "tmpl_name": "template",
            "hand_cbody": ["body"],
            "required_cbody": [["body"]],
        }

    def stop(self):
        return None


class _FakeMatcher:
    call_count = 0

    def __init__(self, cfg, device, coll_env):
        pass

    def forward(self, tmpl_sample, obj_sample):
        type(self).call_count += 1
        count = 2
        return {
            "grasp_pose": torch.tensor(
                [[0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0]],
                dtype=torch.float32,
            ),
            "grasp_qpos": torch.tensor([[0.1], [0.2]], dtype=torch.float32),
            "obj_cp_w": torch.zeros((count, 1, 3), dtype=torch.float32),
            "obj_cn_w": torch.ones((count, 1, 3), dtype=torch.float32),
            "hand_cpn_w": torch.zeros((count, 1, 6), dtype=torch.float32),
            "ext_center": torch.zeros((count, 3), dtype=torch.float32),
            "ext_wrench": torch.zeros((count, 6), dtype=torch.float32),
            "n_evo": torch.tensor([0, 1], dtype=torch.float32),
            "obj_pose": torch.tensor(
                [[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]],
                dtype=torch.float32,
            ),
            "obj_scale": torch.ones((count, 3), dtype=torch.float32),
            "obj_id": torch.tensor([0, 1], dtype=torch.int64),
        }


class _FakeFilter:
    seeds = []

    def __init__(self, cfg, device, coll_env):
        pass

    def forward(self, data, deterministic_seed=None):
        type(self).seeds.append(deterministic_seed)
        return data


def _batch():
    return {
        "scene_cfg": [{"scene_id": "scene/a"}, {"scene_id": "scene/b"}],
        "scene_path": ["cfg/scene_a.npy", "cfg/scene_b.npy"],
        "col_plane": None,
        "col_mesh": [("a", object()), ("b", object())],
        "rot_o2c_init": torch.zeros((2, 1, 3, 3), dtype=torch.float32),
        "trans_o2c_init": torch.zeros((2, 1, 3), dtype=torch.float32),
    }


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DeterministicInitResumeTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.cfg = OmegaConf.create(
            {
                "tmpl_name": "template",
                "init_tmpl_dir": "unused-initial",
                "new_tmpl_dir": "unused-snapshot",
                "init_dir": str(self.root / "init_data"),
                "tmpl_max_buf": 1024,
                "n_worker": 2,
                "skip_done": True,
                "tmpl_snapshot_deterministic": True,
                "tmpl_snapshot_seed": 12,
                "init_gpu": [0],
                "hand_name": "sharpa",
                "hand_skt_path": "unused-skeleton",
                "hand": {"xml_path": "unused.xml"},
                "op": {
                    "device": "cpu",
                    "epoch": 1,
                    "epoch_offset": 0,
                    "object": {},
                    "matcher": {},
                    "filter": {},
                },
            }
        )
        _FakeMatcher.call_count = 0
        _FakeFilter.seeds = []
        self.loader_calls = []

    def tearDown(self):
        self.temp_dir.cleanup()

    def _fake_object_loader(self, cfg, n_worker, **kwargs):
        self.loader_calls.append((n_worker, dict(kwargs)))
        return [_batch()]

    def _patches(self):
        return (
            mock.patch.object(gen_init, "get_template_names", return_value=["template"]),
            mock.patch.object(
                gen_init, "get_object_dataloader", side_effect=self._fake_object_loader
            ),
            mock.patch.object(gen_init, "WarpCollisionEnv", _FakeCollisionEnv),
            mock.patch.object(gen_init, "HandObjMatcher", _FakeMatcher),
            mock.patch.object(gen_init, "InitFilter", _FakeFilter),
            mock.patch.object(gen_init, "HandTemplateLoader", _FakeTemplateLoader),
        )

    def _operate(self):
        patches = self._patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            gen_init.operate_init(self.cfg)

    def test_partial_batch_crash_is_replayed_without_skipping_siblings(self):
        real_save = gen_init._atomic_save_init_output
        save_calls = 0

        def crash_on_second_output(path, payload):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 2:
                raise RuntimeError("injected crash")
            return real_save(path, payload)

        with mock.patch.object(
            gen_init,
            "_atomic_save_init_output",
            side_effect=crash_on_second_output,
        ):
            with self.assertRaisesRegex(RuntimeError, "injected crash"):
                self._operate()

        outputs_after_crash = sorted((self.root / "init_data").rglob("*.npy"))
        self.assertEqual(len(outputs_after_crash), 1)
        first_digest = _sha256(outputs_after_crash[0])

        self._operate()
        outputs_after_resume = sorted((self.root / "init_data").rglob("*.npy"))
        self.assertEqual(len(outputs_after_resume), 2)
        self.assertEqual(_sha256(outputs_after_crash[0]), first_digest)
        resumed_hashes = {str(path): _sha256(path) for path in outputs_after_resume}
        matcher_calls_after_resume = _FakeMatcher.call_count

        # Standalone deterministic init safely replays the whole template.  The
        # runner's per-template completion marker provides the fast skip after a
        # fully successful dexrun, avoiding millions of per-batch marker files.
        self._operate()
        self.assertEqual(_FakeMatcher.call_count, matcher_calls_after_resume + 1)
        self.assertEqual(
            resumed_hashes,
            {str(path): _sha256(path) for path in outputs_after_resume},
        )
        self.assertTrue(
            all(call[1]["deterministic_sampling"] for call in self.loader_calls)
        )
        self.assertTrue(all(seed is not None for seed in _FakeFilter.seeds))

    def test_filter_private_rng_is_resume_and_global_state_independent(self):
        cfg = OmegaConf.create(
            {
                "general": {"n_final": 2, "min_ratio": 0.5, "max_ratio": 0.5},
                "choice": {},
            }
        )
        init_filter = gen_init.InitFilter(cfg, torch.device("cpu"), None)

        def choice_filter(instance, data):
            valid = torch.zeros_like(data["obj_id"], dtype=torch.bool)
            for obj_id in (0, 1):
                candidates = torch.where(data["obj_id"] == obj_id)[0]
                index = instance._python_rng.randint(0, len(candidates) - 1)
                valid[candidates[index]] = True
            return valid

        init_filter._choice_filter = types.MethodType(choice_filter, init_filter)

        def run(global_seed):
            random.seed(global_seed)
            torch.manual_seed(global_seed)
            python_before = random.getstate()
            torch_before = torch.get_rng_state().clone()
            result = init_filter.forward(
                {
                    "obj_id": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
                    "value": torch.arange(8),
                },
                deterministic_seed=123456,
            )
            self.assertEqual(python_before, random.getstate())
            self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))
            return result

        first = run(1)
        second = run(999)
        self.assertTrue(torch.equal(first["obj_id"], second["obj_id"]))
        self.assertTrue(torch.equal(first["value"], second["value"]))


if __name__ == "__main__":
    unittest.main()
