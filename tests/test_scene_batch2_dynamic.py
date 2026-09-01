import unittest
from unittest import mock

import numpy as np

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.op.gen_grasp_admm import SceneTaskChunk
from dexonomy.qp.qp_single import QPShadowMismatch
from dexonomy.util.packed_dataset import PackedRecordRef


def _config(*, device="cuda", hand_name="sharpa", runtime="exact_cache"):
    return {
        "init_dir": "/init",
        "strict_worker_errors": True,
        "hand_name": hand_name,
        "legacy_api": False,
        "tmpl_upd_mode": "hybrid",
        "op": {
            "grasp": {
                "device": device,
                "packed_reader_cache_size": 7,
                "mesh_query_backend": "warp_raw",
                "mujoco_model_backend": "scene_cache",
                "step": 100,
                "step_obj": 1,
                "step_hand": 1,
                "substep": 10,
                "rho_admm": 1e3,
                "lr_obj": 2e-4,
                "square_res": True,
                "fix_hand_local_cp": False,
                "qp_backend": "clarabel_cpu",
                "runtime_backend": runtime,
                "opt_miu_coef": [0.1, 0.0],
            }
        },
    }


def _record(nc, *, legacy=False):
    names = [f"body-{index}" for index in range(nc)]
    hand = np.zeros((nc, 6), dtype=np.float64)
    obj = np.ones((nc, 6), dtype=np.float64)
    if legacy:
        return {
            "hand_contact_body_names": names,
            "hand_worldframe_contacts": hand,
            "obj_worldframe_contacts": obj,
        }
    return {
        "hand_cbody": names,
        "hand_cpn_w": hand,
        "obj_cpn_w": obj,
    }


def _loaded(value):
    loaded = mock.Mock()
    loaded.item.return_value = value
    return loaded


def _path(param):
    if len(param) >= 4:
        return param[3].input_path
    return grasp_module._grasp_input_path(param[0], param[1])


def _consume_preloaded(param):
    cfg = param[1]
    grasp_cfg = cfg["op"]["grasp"]
    input_path, _data, _seconds = grasp_module._consume_grasp_record(
        param, cfg, grasp_cfg
    )
    return input_path


class DynamicSceneBatch2Test(unittest.TestCase):
    def _run_normal(
        self, contact_counts, *, legacy=False, template_indices=None
    ):
        cfg = _config()
        if template_indices is None:
            template_indices = range(len(contact_counts))
        template_indices = tuple(template_indices)
        self.assertEqual(len(template_indices), len(contact_counts))
        paths = [
            f"/init/template-{template_index:03d}/scene/000.npy"
            for template_index in template_indices
        ]
        records = {
            path: _record(nc, legacy=legacy)
            for path, nc in zip(paths, contact_counts)
        }
        chunk = SceneTaskChunk(
            ("scene",),
            0,
            tuple((path, cfg, 2) for path in paths),
        )
        pair_calls = []
        scalar_calls = []

        def load(path, allow_pickle):
            self.assertTrue(allow_pickle)
            return _loaded(records[path])

        def pair(params):
            pair_calls.append(tuple(_consume_preloaded(param) for param in params))
            return [_path(param) for param in params]

        def scalar(param):
            scalar_calls.append(_consume_preloaded(param))
            return _path(param)

        with (
            mock.patch.object(grasp_module.np, "load", side_effect=load) as loader,
            mock.patch.object(grasp_module, "_batch2_grasp", side_effect=pair),
            mock.patch.object(
                grasp_module, "_scene_scalar_grasp", side_effect=scalar
            ),
            mock.patch.object(grasp_module, "_ensure_isolated_grasp_worker"),
        ):
            results = grasp_module._isolated_scene_chunk_worker(chunk)
        self.assertEqual(loader.call_count, len(paths))
        self.assertEqual(results, paths)
        return paths, pair_calls, scalar_calls

    def test_arbitrary_added_template_counts_and_odd_even_records(self):
        # Each path deliberately belongs to a different template.  There is no
        # special case for the original 33, nor for an epoch adding template 34.
        for template_count in (9, 10, 11, 34):
            with self.subTest(template_count=template_count):
                paths, pairs, scalars = self._run_normal([6] * template_count)
                self.assertEqual(len(pairs), template_count // 2)
                self.assertEqual(
                    scalars,
                    [] if template_count % 2 == 0 else [paths[-1]],
                )

    def test_mixed_actual_nc_pairs_next_match_and_restores_canonical_slots(self):
        counts = [3, 4, 3, 5, 4, 6, 7, 5, 6]
        paths, pairs, scalars = self._run_normal(counts)
        self.assertEqual(
            pairs,
            [
                (paths[0], paths[2]),
                (paths[1], paths[4]),
                (paths[3], paths[7]),
                (paths[5], paths[8]),
            ],
        )
        self.assertEqual(scalars, [paths[6]])

    def test_legacy_contact_aliases_participate_in_the_same_dynamic_pairing(self):
        paths, pairs, scalars = self._run_normal([8, 8, 9], legacy=True)
        self.assertEqual(pairs, [(paths[0], paths[1])])
        self.assertEqual(scalars, [paths[2]])

    def test_normal_records_are_decoded_exactly_once_even_for_scalar_tail(self):
        paths, pairs, scalars = self._run_normal([4, 4, 4])
        self.assertEqual(pairs, [(paths[0], paths[1])])
        self.assertEqual(scalars, [paths[2]])

    def test_resume_subset_is_streamed_without_original_cardinality_assumptions(self):
        # A resume filter runs before SceneTaskChunk construction.  The worker
        # therefore sees only this sparse canonical remainder and must neither
        # reconstruct nor assume the ten records that preceded it.
        paths, pairs, scalars = self._run_normal(
            [5, 5, 5], template_indices=(1, 4, 9)
        )
        self.assertEqual(pairs, [(paths[0], paths[1])])
        self.assertEqual(scalars, [paths[2]])

    def test_packed_records_are_decoded_exactly_once(self):
        cfg = _config()
        refs = tuple(
            PackedRecordRef(
                "/packs/template.dxnp", f"template-{index}/scene/000.npy"
            )
            for index in range(5)
        )
        records = {
            ref.logical_path: _record((3, 4, 3, 4, 5)[index])
            for index, ref in enumerate(refs)
        }
        chunk = SceneTaskChunk(
            ("scene",), 0, tuple((ref, cfg, 2) for ref in refs)
        )
        seen_cache_sizes = []

        def load(ref, cache_size):
            seen_cache_sizes.append(cache_size)
            return records[ref.logical_path]

        def pair(params):
            return [_consume_preloaded(param) for param in params]

        with (
            mock.patch.object(
                grasp_module, "load_packed_record", side_effect=load
            ) as loader,
            mock.patch.object(
                grasp_module.np,
                "load",
                side_effect=AssertionError("packed input used np.load"),
            ),
            mock.patch.object(grasp_module, "_batch2_grasp", side_effect=pair),
            mock.patch.object(
                grasp_module,
                "_scene_scalar_grasp",
                side_effect=_consume_preloaded,
            ),
            mock.patch.object(grasp_module, "_ensure_isolated_grasp_worker"),
        ):
            results = grasp_module._isolated_scene_chunk_worker(chunk)

        expected = [
            grasp_module.logical_input_path(cfg["init_dir"], ref) for ref in refs
        ]
        self.assertEqual(results, expected)
        self.assertEqual(loader.call_count, len(refs))
        self.assertEqual(seen_cache_sizes, [7] * len(refs))

    def test_invalid_contact_shapes_delegate_once_to_strict_scalar(self):
        invalid_records = (
            {
                "hand_cbody": ["a", "b"],
                "hand_cpn_w": np.zeros((1, 6)),
                "obj_cpn_w": np.zeros((2, 6)),
            },
            {
                "hand_cbody": [],
                "hand_cpn_w": np.zeros((0, 6)),
                "obj_cpn_w": np.zeros((0, 6)),
            },
            {
                "hand_cbody": "not-a-contact-list",
                "hand_cpn_w": np.zeros((1, 6)),
                "obj_cpn_w": np.zeros((1, 6)),
            },
            {
                "hand_cbody": ["a"],
                "hand_cpn_w": np.zeros((1, 6)),
            },
            {
                "hand_cbody": ["a", "b"],
                "hand_cpn_w": np.zeros((2, 5)),
                "obj_cpn_w": np.zeros((2, 6)),
            },
            {
                "hand_cbody": ["a", "b"],
                "hand_cpn_w": [[0.0] * 6, [0.0] * 5],
                "obj_cpn_w": np.zeros((2, 6)),
            },
            {
                "hand_cbody": np.zeros((2, 1), dtype=object),
                "hand_cpn_w": np.zeros((2, 6)),
                "obj_cpn_w": np.zeros((2, 6)),
            },
        )
        sentinel = ValueError("scalar numeric shape failure")
        for index, record in enumerate(invalid_records):
            with self.subTest(index=index):
                path = f"/init/template/scene/{index:03d}.npy"
                chunk = SceneTaskChunk(
                    ("scene",), 0, ((path, _config(), 2),)
                )
                with (
                    mock.patch.object(
                        grasp_module.np, "load", return_value=_loaded(record)
                    ) as loader,
                    mock.patch.object(grasp_module, "_batch2_grasp") as batch,
                    mock.patch.object(
                        grasp_module,
                        "_scene_scalar_grasp",
                        side_effect=sentinel,
                    ) as scalar,
                ):
                    with self.assertRaisesRegex(
                        ValueError, "scalar numeric shape failure"
                    ) as raised:
                        grasp_module._isolated_scene_chunk_worker(chunk)
                self.assertIs(raised.exception, sentinel)
                self.assertEqual(loader.call_count, 1)
                self.assertEqual(scalar.call_count, 1)
                self.assertIsInstance(
                    scalar.call_args.args[0][3],
                    grasp_module._PreloadedGraspRecord,
                )
                batch.assert_not_called()

    def test_unsupported_configs_use_untouched_three_tuple_scalar_path(self):
        non_strict = _config()
        non_strict["strict_worker_errors"] = False
        configs = (
            _config(device="cpu"),
            _config(hand_name="shadow"),
            _config(runtime="baseline"),
            non_strict,
        )
        params = tuple(
            (f"/init/t-{index}/scene/000.npy", cfg, 2)
            for index, cfg in enumerate(configs)
        )
        chunk = SceneTaskChunk(("scene",), 0, params)
        with (
            mock.patch.object(
                grasp_module,
                "_scene_scalar_grasp",
                side_effect=lambda param: _path(param),
            ) as scalar,
            mock.patch.object(grasp_module, "_load_grasp_record_once") as loader,
            mock.patch.object(grasp_module, "_batch2_grasp") as batch,
        ):
            results = grasp_module._isolated_scene_chunk_worker(chunk)
        self.assertEqual(results, [param[0] for param in params])
        self.assertEqual(scalar.call_args_list, [mock.call(param) for param in params])
        self.assertTrue(all(len(call.args[0]) == 3 for call in scalar.call_args_list))
        loader.assert_not_called()
        batch.assert_not_called()

    def test_every_validated_profile_field_is_required_for_automatic_batch2(self):
        def top(name, value):
            return lambda cfg: cfg.__setitem__(name, value)

        def grasp(name, value):
            return lambda cfg: cfg["op"]["grasp"].__setitem__(name, value)

        deviations = (
            ("strict", top("strict_worker_errors", False)),
            ("legacy", top("legacy_api", True)),
            ("hand", top("hand_name", "shadow")),
            ("template_update", top("tmpl_upd_mode", "real")),
            ("device", grasp("device", "cpu")),
            ("qp", grasp("qp_backend", "clarabel_direct")),
            ("runtime", grasp("runtime_backend", "baseline")),
            ("mesh", grasp("mesh_query_backend", "trimesh")),
            ("mujoco", grasp("mujoco_model_backend", "fresh_compile")),
            ("step", grasp("step", 99)),
            ("step_obj", grasp("step_obj", 2)),
            ("step_hand", grasp("step_hand", 2)),
            ("substep", grasp("substep", 9)),
            ("rho", grasp("rho_admm", 999.0)),
            ("lr", grasp("lr_obj", 1e-4)),
            ("square", grasp("square_res", False)),
            ("fixed_cp", grasp("fix_hand_local_cp", True)),
            ("friction", grasp("opt_miu_coef", [0.2, 0.0])),
            (
                "missing_step",
                lambda cfg: cfg["op"]["grasp"].pop("step"),
            ),
        )
        valid = _config()
        self.assertIsNotNone(
            grasp_module._batch2_scene_config_signature(
                ("/init/valid/scene/0.npy", valid, 2)
            )
        )

        params = []
        for index, (name, mutate) in enumerate(deviations):
            cfg = _config()
            mutate(cfg)
            param = (f"/init/{name}/scene/{index}.npy", cfg, 2)
            with self.subTest(name=name):
                self.assertIsNone(
                    grasp_module._batch2_scene_config_signature(param)
                )
            params.append(param)
        chunk = SceneTaskChunk(("scene",), 0, tuple(params))
        with (
            mock.patch.object(
                grasp_module,
                "_scene_scalar_grasp",
                side_effect=lambda param: param[0],
            ) as scalar,
            mock.patch.object(grasp_module, "_load_grasp_record_once") as loader,
            mock.patch.object(grasp_module, "_batch2_grasp") as batch,
        ):
            self.assertEqual(
                grasp_module._isolated_scene_chunk_worker(chunk),
                [param[0] for param in params],
            )
        self.assertEqual(scalar.call_count, len(params))
        loader.assert_not_called()
        batch.assert_not_called()

    def test_hard_pair_numeric_error_propagates_without_scalar_replay(self):
        cfg = _config()
        paths = ("/init/a/scene/0.npy", "/init/b/scene/0.npy")
        chunk = SceneTaskChunk(
            ("scene",), 0, tuple((path, cfg, 2) for path in paths)
        )
        with (
            mock.patch.object(
                grasp_module.np,
                "load",
                side_effect=[_loaded(_record(6)), _loaded(_record(6))],
            ),
            mock.patch.object(
                grasp_module,
                "_batch2_grasp",
                side_effect=QPShadowMismatch("strict numeric mismatch"),
            ),
            mock.patch.object(grasp_module, "_scene_scalar_grasp") as scalar,
            mock.patch.object(grasp_module, "_ensure_isolated_grasp_worker"),
        ):
            with self.assertRaisesRegex(QPShadowMismatch, "strict numeric"):
                grasp_module._isolated_scene_chunk_worker(chunk)
        scalar.assert_not_called()

    def test_same_key_is_paired_immediately_not_accumulated(self):
        cfg = _config()
        paths = [f"/init/t-{index}/scene/0.npy" for index in range(4)]
        chunk = SceneTaskChunk(
            ("scene",), 0, tuple((path, cfg, 2) for path in paths)
        )
        events = []

        def load(path, allow_pickle):
            events.append(("load", path))
            return _loaded(_record(5))

        def pair(params):
            pair_paths = tuple(_path(param) for param in params)
            events.append(("pair", pair_paths))
            return list(pair_paths)

        with (
            mock.patch.object(grasp_module.np, "load", side_effect=load),
            mock.patch.object(grasp_module, "_batch2_grasp", side_effect=pair),
            mock.patch.object(grasp_module, "_scene_scalar_grasp") as scalar,
            mock.patch.object(grasp_module, "_ensure_isolated_grasp_worker"),
        ):
            results = grasp_module._isolated_scene_chunk_worker(chunk)
        self.assertEqual(results, paths)
        self.assertEqual(
            events,
            [
                ("load", paths[0]),
                ("load", paths[1]),
                ("pair", (paths[0], paths[1])),
                ("load", paths[2]),
                ("load", paths[3]),
                ("pair", (paths[2], paths[3])),
            ],
        )
        scalar.assert_not_called()

    def test_private_scalar_scene_oracle_remains_in_canonical_order(self):
        cfg = _config()
        params = tuple(
            (f"/init/t-{index}/scene/0.npy", cfg, 2) for index in range(3)
        )
        chunk = SceneTaskChunk(("scene",), 0, params)
        with mock.patch.object(
            grasp_module,
            "_isolated_grasp_worker",
            side_effect=lambda param: param[0],
        ) as scalar:
            results = grasp_module._isolated_scene_chunk_scalar_oracle_worker(
                chunk
            )
        self.assertEqual(results, [param[0] for param in params])
        self.assertEqual(scalar.call_args_list, [mock.call(param) for param in params])


class PreloadedRecordAccountingTest(unittest.TestCase):
    def test_single_wrapper_adds_preload_time_to_input_wall(self):
        runtime = mock.Mock()
        param = (
            "/init/t/scene/0.npy",
            {"strict_worker_errors": True},
            2,
            grasp_module._PreloadedGraspRecord(
                "/init/t/scene/0.npy", _record(4), 2.5
            ),
        )
        with (
            mock.patch.object(grasp_module, "_single_grasp_impl", return_value=param[0]),
            mock.patch.object(grasp_module, "mesh_query_runtime", return_value=runtime),
        ):
            self.assertEqual(grasp_module._single_grasp(param), param[0])
        runtime.increment.assert_called_once_with("input_wall_logical_count")
        elapsed = runtime.add_time.call_args.args[1]
        self.assertGreaterEqual(elapsed, 2.5)
        runtime.flush.assert_called_once_with()

    def test_preloaded_path_mismatch_is_rejected_before_consumption(self):
        cfg = _config()
        param = (
            "/init/t/scene/0.npy",
            cfg,
            2,
            grasp_module._PreloadedGraspRecord(
                "/init/other/scene/0.npy", _record(4), 0.1
            ),
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            grasp_module._consume_grasp_record(
                param, cfg, cfg["op"]["grasp"]
            )


if __name__ == "__main__":
    unittest.main()
