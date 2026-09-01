from __future__ import annotations

import ast
import inspect
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import textwrap
import unittest

from hydra import compose, initialize_config_module
from hydra.errors import ConfigCompositionException
import mujoco
import numpy as np

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.op.gen_grasp_admm import (
    create_hand_projection_oracle_context,
    create_sharpa_projection_plan,
    project_to_hand_scalar_oracle,
)
from dexonomy.util.sharpa_projection_exact import (
    ExactCachedProximityQuery,
    build_sharpa_projection_plan,
    project_to_sharpa_exact,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SHARPA_XML = REPO_ROOT / "assets/hand/sharpa/right.xml"


def _spawn_projection_plan_probe(queue) -> None:
    """Build a plan after spawn, without receiving parent geometry state."""

    model = mujoco.MjModel.from_xml_path(str(SHARPA_XML))
    env = _env_from_model(model)
    names = ["right_hand_C_MC", "right_hand_C_MC"]
    plan = create_sharpa_projection_plan(env, names)
    geom_id = int(plan.geom_ids[0])
    queue.put(
        {
            "contacts": plan.hand_cbody,
            "duplicate_geom": int(plan.geom_ids[0]) == int(plan.geom_ids[1]),
            "exact_mesh_proxy": isinstance(
                plan.mesh_proxies[geom_id], ExactCachedProximityQuery
            ),
            "arrays_read_only": all(
                not getattr(plan, field).flags.writeable
                for field in (
                    "body_ids",
                    "geom_ids",
                    "geom_types",
                    "geom_sizes",
                    "geom_positions",
                    "geom_rotations",
                )
            ),
        }
    )


def _env_from_model(model: mujoco.MjModel):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return SimpleNamespace(
        _model=model,
        _data=data,
        _cfg=SimpleNamespace(hand_prefix=""),
    )


def _context_and_plan(env, names: list[str]):
    context = create_hand_projection_oracle_context(
        env,
        names,
        geom_filter="collision",
    )
    plan = build_sharpa_projection_plan(
        env,
        names,
        context.proxyes,
        context.selected_geom_ids,
    )
    return context, plan


def _world_from_local(local_points: np.ndarray, env, plan) -> np.ndarray:
    body_rotations = env._data.xmat[plan.body_ids].reshape(-1, 3, 3)
    body_positions = env._data.xpos[plan.body_ids]
    geom_positions = body_positions + (
        body_rotations @ plan.geom_positions[..., None]
    ).squeeze(-1)
    geom_rotations = body_rotations @ plan.geom_rotations
    return (
        local_points[:, None, :]
        @ np.swapaxes(geom_rotations, -1, -2)
    ).squeeze(1) + geom_positions


def _assert_scalar_oracle_exact(
    points: np.ndarray,
    names: list[str],
    env,
    context,
    plan,
) -> None:
    reference = project_to_hand_scalar_oracle(
        points,
        names,
        env,
        context,
        geom_filter="collision",
    )
    candidate = project_to_sharpa_exact(points, env, plan)
    for reference_array, candidate_array in zip(reference, candidate):
        # array_equal is the acceptance rule used by the strict real-data
        # oracle.  The uint8 check additionally catches a signed-zero change,
        # which array_equal deliberately treats as numerically equal.
        assert np.array_equal(reference_array, candidate_array)
        assert np.array_equal(
            np.ascontiguousarray(reference_array).view(np.uint8),
            np.ascontiguousarray(candidate_array).view(np.uint8),
        )


def _cylinder_cases(radius: float, half_length: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    radius_in = np.nextafter(radius, 0.0)
    radius_out = np.nextafter(radius, np.inf)
    length_in = np.nextafter(half_length, 0.0)
    length_out = np.nextafter(half_length, np.inf)
    boundaries = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [-0.0, 0.0, -0.0],
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [radius_in, 0.0, 0.0],
            [radius_out, 0.0, 0.0],
            [0.0, 0.0, half_length],
            [0.0, 0.0, -half_length],
            [0.0, 0.0, length_in],
            [0.0, 0.0, length_out],
            [radius, 0.0, half_length],
            [radius, 0.0, -half_length],
            [2.0 * radius, 0.0, 0.0],
            [0.0, 0.0, 2.0 * half_length],
            [2.0 * radius, 0.0, 2.0 * half_length],
            [radius - half_length, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    random_points = rng.uniform(-1.0, 1.0, size=(64, 3))
    random_points[:, :2] *= 2.5 * radius
    random_points[:, 2] *= 2.5 * half_length
    return np.concatenate([boundaries, random_points], axis=0)


def _check_real_sharpa_xml_cylinders(dtype) -> None:
    model = mujoco.MjModel.from_xml_path(str(SHARPA_XML))
    env = _env_from_model(model)
    rng = np.random.default_rng(20260825)

    cylinder_ids = np.flatnonzero(
        model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    )
    # This assertion keeps the test tied to every cylinder that is actually in
    # the checked-in Sharpa XML instead of silently exercising a synthetic
    # approximation.
    assert cylinder_ids.size == 5
    assert np.all(model.geom_contype[cylinder_ids] != 0)
    assert np.all(model.geom_conaffinity[cylinder_ids] != 0)

    names: list[str] = []
    expected_geom_ids: list[int] = []
    local_groups: list[np.ndarray] = []
    for order, geom_id_raw in enumerate(cylinder_ids):
        geom_id = int(geom_id_raw)
        body_name = model.body(int(model.geom_bodyid[geom_id])).name
        cases = _cylinder_cases(
            float(model.geom_size[geom_id, 0]),
            float(model.geom_size[geom_id, 1]),
            seed=1000 + order,
        )
        names.extend([body_name] * len(cases))
        expected_geom_ids.extend([geom_id] * len(cases))
        local_groups.append(cases)

    context, plan = _context_and_plan(env, names)
    assert tuple(expected_geom_ids) == context.selected_geom_ids
    assert np.all(plan.geom_types == mujoco.mjtGeom.mjGEOM_CYLINDER)
    local_points = np.concatenate(local_groups, axis=0)

    # Exercise the real articulated body transforms, not just the XML's rest
    # pose.  Each state is compared only to the original per-contact oracle.
    for _ in range(3):
        for joint_id in range(model.njnt):
            qpos_address = int(model.jnt_qposadr[joint_id])
            lower, upper = model.jnt_range[joint_id]
            env._data.qpos[qpos_address] = rng.uniform(lower, upper)
        mujoco.mj_forward(model, env._data)
        points = _world_from_local(local_points, env, plan).astype(dtype)
        _assert_scalar_oracle_exact(points, names, env, context, plan)


PRIMITIVE_XML = """
<mujoco model="sharpa_projection_primitives">
  <worldbody>
    <body name="box_body" pos="0.11 -0.07 0.03" quat="0.9238795 0 0.3826834 0">
      <geom name="box_collision" type="box" size="0.03 0.02 0.01"
            pos="0.005 -0.004 0.003" quat="0.9659258 0.258819 0 0"/>
    </body>
    <body name="sphere_body" pos="-0.08 0.04 0.09" quat="0.8660254 0 0 0.5">
      <geom name="sphere_collision" type="sphere" size="0.025"
            pos="-0.003 0.002 0.004"/>
    </body>
    <body name="cylinder_body" pos="0.03 0.08 -0.05" quat="0.7071068 0.7071068 0 0">
      <geom name="cylinder_collision" type="cylinder" size="0.02 0.035"
            pos="0.006 0.001 -0.002" quat="0.8660254 0 0.5 0"/>
    </body>
    <body name="capsule_body" pos="-0.04 -0.06 0.07" quat="0.9238795 0 0 0.3826834">
      <geom name="capsule_collision" type="capsule" size="0.018 0.03"
            pos="-0.002 0.005 0.001" quat="0.9659258 0.258819 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


DYNAMIC_BODY_XML = """
<mujoco model="sharpa_projection_dynamic_pose">
  <worldbody>
    <body name="moving_body">
      <joint name="slide" type="slide" axis="1 0 0" range="-0.2 0.2"/>
      <geom name="box_collision" type="box" size="0.03 0.02 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""


def _box_cases(half_extents: np.ndarray, rng) -> np.ndarray:
    cases = [np.zeros(3, dtype=np.float64)]
    for axis in range(3):
        for sign in (-1.0, 1.0):
            face = np.zeros(3, dtype=np.float64)
            face[axis] = sign * half_extents[axis]
            cases.append(face)
            inside = face.copy()
            inside[axis] = np.nextafter(face[axis], 0.0)
            cases.append(inside)
            outside = face.copy()
            outside[axis] = np.nextafter(
                face[axis], sign * np.inf
            )
            cases.append(outside)
    cases.extend(
        [
            half_extents.copy(),
            -half_extents.copy(),
            np.asarray([half_extents[0], half_extents[1], 0.0]),
            np.asarray([-0.0, 0.0, 0.0]),
        ]
    )
    random_points = rng.uniform(-2.5, 2.5, size=(64, 3)) * half_extents
    return np.concatenate(
        [np.asarray(cases, dtype=np.float64), random_points], axis=0
    )


def _sphere_cases(radius: float, rng) -> np.ndarray:
    cases = [np.zeros(3, dtype=np.float64), np.asarray([-0.0, 0.0, -0.0])]
    for axis in range(3):
        for sign in (-1.0, 1.0):
            surface = np.zeros(3, dtype=np.float64)
            surface[axis] = sign * radius
            cases.append(surface)
            inside = surface.copy()
            inside[axis] = np.nextafter(surface[axis], 0.0)
            cases.append(inside)
            outside = surface.copy()
            outside[axis] = np.nextafter(
                surface[axis], sign * np.inf
            )
            cases.append(outside)
    random_points = rng.uniform(-2.5 * radius, 2.5 * radius, size=(64, 3))
    return np.concatenate(
        [np.asarray(cases, dtype=np.float64), random_points], axis=0
    )


def _capsule_cases(radius: float, half_length: float, rng) -> np.ndarray:
    cases = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [-0.0, 0.0, -0.0],
            [radius, 0.0, 0.0],
            [0.0, 0.0, half_length],
            [0.0, 0.0, -half_length],
            [0.0, 0.0, np.nextafter(half_length, np.inf)],
            [0.0, 0.0, np.nextafter(-half_length, -np.inf)],
            [radius, 0.0, half_length],
            [radius, 0.0, -half_length],
        ],
        dtype=np.float64,
    )
    random_points = rng.uniform(-1.0, 1.0, size=(64, 3))
    random_points[:, :2] *= 2.5 * radius
    random_points[:, 2] *= 2.5 * half_length
    return np.concatenate([cases, random_points], axis=0)


def _check_all_supported_primitives_at_boundaries(dtype) -> None:
    env = _env_from_model(mujoco.MjModel.from_xml_string(PRIMITIVE_XML))
    rng = np.random.default_rng(9173)
    specs = [
        (
            "box_body",
            _box_cases(np.asarray([0.03, 0.02, 0.01]), rng),
            mujoco.mjtGeom.mjGEOM_BOX,
        ),
        ("sphere_body", _sphere_cases(0.025, rng), mujoco.mjtGeom.mjGEOM_SPHERE),
        (
            "cylinder_body",
            _cylinder_cases(0.02, 0.035, seed=281),
            mujoco.mjtGeom.mjGEOM_CYLINDER,
        ),
        (
            "capsule_body",
            _capsule_cases(0.018, 0.03, rng),
            mujoco.mjtGeom.mjGEOM_CAPSULE,
        ),
    ]
    names: list[str] = []
    local_groups: list[np.ndarray] = []
    expected_types: list[int] = []
    for name, cases, geom_type in specs:
        names.extend([name] * len(cases))
        local_groups.append(cases)
        expected_types.extend([int(geom_type)] * len(cases))

    context, plan = _context_and_plan(env, names)
    assert np.array_equal(plan.geom_types, np.asarray(expected_types))
    local_points = np.concatenate(local_groups, axis=0)
    points = _world_from_local(local_points, env, plan).astype(dtype)
    _assert_scalar_oracle_exact(points, names, env, context, plan)


def _check_unsupported_primitive_is_rejected_without_fallback() -> None:
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body name="ellipsoid_body">
              <geom type="ellipsoid" size="0.03 0.02 0.01"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    env = _env_from_model(model)
    try:
        create_sharpa_projection_plan(env, ["ellipsoid_body"])
    except ValueError as error:
        assert "box, sphere, cylinder, capsule, and mesh" in str(error)
    else:
        raise AssertionError("unsupported ellipsoid unexpectedly used a fallback")


class SharpaProjectionExactTest(unittest.TestCase):
    def test_real_sharpa_xml_cylinders_match_scalar_oracle(self) -> None:
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                _check_real_sharpa_xml_cylinders(dtype)

    def test_all_supported_primitives_match_scalar_oracle_at_boundaries(
        self,
    ) -> None:
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                _check_all_supported_primitives_at_boundaries(dtype)

    def test_unsupported_primitive_is_rejected_without_fallback(self) -> None:
        _check_unsupported_primitive_is_rejected_without_fallback()

    def test_production_plan_uses_exact_mesh_cache_and_keeps_duplicates(
        self,
    ) -> None:
        env = _env_from_model(mujoco.MjModel.from_xml_path(str(SHARPA_XML)))
        names = ["right_hand_C_MC", "right_hand_C_MC"]
        plan = create_sharpa_projection_plan(env, names)

        self.assertEqual(plan.hand_cbody, tuple(names))
        self.assertEqual(int(plan.geom_ids[0]), int(plan.geom_ids[1]))
        geom_id = int(plan.geom_ids[0])
        self.assertIsInstance(
            plan.mesh_proxies[geom_id], ExactCachedProximityQuery
        )
        self.assertEqual(
            sum(proxy is not None for proxy in plan.mesh_proxies),
            1,
        )

    def test_plan_metadata_is_read_only_but_body_pose_is_live(self) -> None:
        env = _env_from_model(mujoco.MjModel.from_xml_string(DYNAMIC_BODY_XML))
        plan = create_sharpa_projection_plan(env, ["moving_body"])
        static_fields = (
            "body_ids",
            "geom_ids",
            "geom_types",
            "geom_sizes",
            "geom_positions",
            "geom_rotations",
        )
        snapshots = {
            field: np.array(getattr(plan, field), copy=True)
            for field in static_fields
        }
        for field in static_fields:
            self.assertFalse(getattr(plan, field).flags.writeable)
        with self.assertRaises(ValueError):
            plan.geom_positions[0, 0] = 1.0

        points = np.asarray([[0.06, 0.004, 0.0]], dtype=np.float32)
        before = project_to_sharpa_exact(points, env, plan)
        env._data.qpos[0] = 0.1
        mujoco.mj_forward(env._model, env._data)
        after = project_to_sharpa_exact(points, env, plan)

        self.assertFalse(np.array_equal(before[0], after[0]))
        self.assertFalse(np.array_equal(before[1], after[1]))
        for field, snapshot in snapshots.items():
            self.assertTrue(np.array_equal(getattr(plan, field), snapshot))

    def test_two_environments_never_share_plan_or_mesh_state(self) -> None:
        env_a = _env_from_model(mujoco.MjModel.from_xml_path(str(SHARPA_XML)))
        env_b = _env_from_model(mujoco.MjModel.from_xml_path(str(SHARPA_XML)))
        names = ["right_hand_C_MC", "right_hand_C_MC"]
        plan_a = create_sharpa_projection_plan(env_a, names)
        plan_b = create_sharpa_projection_plan(env_b, names)

        self.assertIsNot(plan_a, plan_b)
        for field in (
            "body_ids",
            "geom_ids",
            "geom_types",
            "geom_sizes",
            "geom_positions",
            "geom_rotations",
        ):
            self.assertFalse(
                np.shares_memory(getattr(plan_a, field), getattr(plan_b, field))
            )
        geom_id = int(plan_a.geom_ids[0])
        proxy_a = plan_a.mesh_proxies[geom_id]
        proxy_b = plan_b.mesh_proxies[geom_id]
        self.assertIsInstance(proxy_a, ExactCachedProximityQuery)
        self.assertIsInstance(proxy_b, ExactCachedProximityQuery)
        self.assertIsNot(proxy_a, proxy_b)
        self.assertIsNot(proxy_a.mesh, proxy_b.mesh)

    def test_spawn_worker_builds_an_independent_exact_plan(self) -> None:
        context = mp.get_context("spawn")
        queue = context.Queue()
        process = context.Process(
            target=_spawn_projection_plan_probe,
            args=(queue,),
        )
        process.start()
        try:
            result = queue.get(timeout=30)
            process.join(timeout=30)
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            queue.close()
            queue.join_thread()

        self.assertEqual(
            result["contacts"],
            ("right_hand_C_MC", "right_hand_C_MC"),
        )
        self.assertTrue(result["duplicate_geom"])
        self.assertTrue(result["exact_mesh_proxy"])
        self.assertTrue(result["arrays_read_only"])

    def test_production_wiring_has_no_oracle_fallback_and_one_d2h(
        self,
    ) -> None:
        source = textwrap.dedent(
            inspect.getsource(grasp_module._single_grasp_impl_body)
        )
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        direct_names = [
            call.func.id
            for call in calls
            if isinstance(call.func, ast.Name)
        ]
        self.assertEqual(direct_names.count("create_sharpa_projection_plan"), 1)
        self.assertEqual(direct_names.count("project_to_sharpa_exact"), 1)
        self.assertNotIn("project_to_hand_scalar_oracle", direct_names)

        projection_branch = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.UnaryOp):
                continue
            operand = node.test.operand
            if (
                isinstance(node.test.op, ast.Not)
                and isinstance(operand, ast.Attribute)
                and operand.attr == "fix_hand_local_cp"
            ):
                projection_branch = node
                break
        self.assertIsNotNone(projection_branch)

        branch_calls = [
            node
            for statement in projection_branch.body
            for node in ast.walk(statement)
            if isinstance(node, ast.Call)
        ]
        exact_call = next(
            call
            for call in branch_calls
            if isinstance(call.func, ast.Name)
            and call.func.id == "project_to_sharpa_exact"
        )
        self.assertIsInstance(exact_call.args[0], ast.Name)
        self.assertEqual(exact_call.args[0].id, "cp_cpu")

        transfer_metrics = []
        for call in branch_calls:
            if not (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "increment"
                and call.args
                and isinstance(call.args[0], ast.Constant)
            ):
                continue
            if call.args[0].value in ("d2h_transfer_count", "cuda_sync_count"):
                transfer_metrics.append(call.args[0].value)
        self.assertEqual(transfer_metrics.count("d2h_transfer_count"), 1)
        self.assertEqual(transfer_metrics.count("cuda_sync_count"), 1)

        cp_cpu_assignments = [
            node
            for statement in projection_branch.body
            for node in ast.walk(statement)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "cp_cpu"
                for target in node.targets
            )
        ]
        self.assertEqual(len(cp_cpu_assignments), 1)

    def test_removed_projection_backend_override_is_rejected(self) -> None:
        with initialize_config_module(
            config_module="dexonomy.config",
            version_base=None,
        ):
            with self.assertRaises(ConfigCompositionException):
                compose(
                    config_name="base",
                    overrides=[
                        "op=grasp_admm",
                        "hand=sharpa",
                        "op.grasp.hand_projection_backend=numpy",
                    ],
                )

        self.assertNotIn(
            "backend",
            inspect.signature(create_sharpa_projection_plan).parameters,
        )
        self.assertNotIn(
            "backend",
            inspect.signature(
                create_hand_projection_oracle_context
            ).parameters,
        )


if __name__ == "__main__":
    unittest.main()
