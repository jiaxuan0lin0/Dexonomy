"""Refine given hand poses into grasps with GraspADMM, callable in-process.

Typical use from a simulator (DAgger): the object pose is known exactly; the
hand pose comes from a retargeted video and only seeds the optimisation::

    from dexonomy.optimize_grasps import optimize_grasps
    results = optimize_grasps(object_mesh, T_world_object, table_z,
                              T_world_r_wrist_init, joints_init, n=20, regularise=True)
    for r in results:
        r["T_world_r_wrist"], r["joints"], r["passed_eval"]

Each call builds a Dexonomy object (convex hull of the mesh, 0.1 kg; plus a
table plane if ``table_z`` is given), ``n`` init records (copy 0 = the given
pose, the others jittered; contacts from ``dexonomy.util.demo_init``), runs
Dexonomy's own GraspADMM worker on each and MuJoCo-evaluates the ones that pass
its filters.  Worker processes stay alive between calls (``GraspOptimizer``),
so only the first call pays for process start-up and CUDA/Warp/JIT warm-up.

Command line (in the dexonomy-gpu environment, on a compute node)::

    python -m dexonomy.optimize_grasps --request req.json --out res.json
    python -m dexonomy.optimize_grasps --serve      # JSON request per stdin line

A request holds the keyword arguments of ``optimize_grasps`` (matrices as
nested lists, ``object_mesh`` as a path); the response is the result list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Orientation and (weak) joint pull only: a video wrist position is often several cm
# from any graspable position, and a translational pull then prevents closure.
DEFAULT_PRIOR = {"prior_joint_stiffness": 0.1, "prior_wrist_trans_stiffness": 0.0,
                 "prior_wrist_rot_stiffness": 1.0}
# The squeeze's total normal force is the request's squeeze_force_n (op.grasp.filter.qp.squeeze_force_n: the caller's
# object's need, its weight over the friction with a safety factor), else Dexonomy's own 10 x the QP's (about 10 N
# whatever the object). The Wuji hands' drives are the vendor's system identification (assets/hand/wuji*/*.xml, kp
# 0.18-0.69 N m/rad, 0.2-2 N m; the tutorial's kp 5 kept as *.kp5): at 10 N the squeeze tipped a 87 g mouse over,
# at about 4 N (3 x its weight / 0.6) both tried grasps lifted it and held (Ego skel/probe/sq_center_s*.log, 2026-11-27).


# --------------------------------------------------------------------- config
def compose_cfgs(hand: str, work_dir: Path, device: str, steps: int, prior: dict | None,
                 plane_margin: float | None) -> tuple[dict, dict]:
    """Plain-dict Dexonomy configs for op=grasp_admm and op=eval."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    common = [
        f"hand={hand}", f"hand_name={hand}", f"asset_root={REPO_ROOT / 'assets'}",
        f"save_dir={work_dir}", "strict_worker_errors=true", "tmpl_upd_mode=disabled",
        "skip_done=false", "skip_traj=true", "debug_name=null",
    ]
    grasp = [
        "op=grasp_admm", "op_name=grasp_admm", f"op.grasp.device={device}", f"op.grasp.step={steps}",
        f"op.grasp.mesh_query_backend={'warp_raw' if device == 'cuda' else 'trimesh'}",
        "op.grasp.qp_backend=clarabel_cpu", "op.grasp.runtime_backend=exact_cache",
    ]
    if plane_margin is not None:
        grasp.append(f"+op.grasp.plane_margin={plane_margin}")
    for key, value in (prior or {}).items():
        grasp.append(f"+op.grasp.{key}={value}")
    with initialize_config_dir(config_dir=str(REPO_ROOT / "dexonomy" / "config"), version_base=None):
        g = compose(config_name="base", overrides=common + grasp)
        e = compose(config_name="base", overrides=common + ["op=eval", "op_name=eval"])
    return OmegaConf.to_container(g, resolve=True), OmegaConf.to_container(e, resolve=True)


# ------------------------------------------------------------------- workers
_WORKER = {}


def _worker_init(device: str, gpu_id: int | None) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import dexonomy.op.gen_grasp_admm as G

    if device == "cuda":
        G.init_worker(gpu_id, True)
    else:
        G.init_worker(None, False)
    _install_filter_probe(G)
    _WORKER.update(G=G, device=device, gpu=gpu_id)


def _install_filter_probe(G) -> None:
    """Record why GraspADMM's grasp filter rejected a sample (for diagnostics)."""
    original = G.GraspFilter.forward

    def forward(self, info):
        ok, ho_c = original(self, info)
        if self.log_name.endswith(" grasp"):
            diag = {"stage": "grasp", "ok": bool(ok), "n_contacts": int(len(ho_c["dist"])),
                    "bodies": sorted(set(ho_c["bn1"])),
                    "final_qpos": np.asarray(self.sim_env.get_hand_qpos(), dtype=np.float64).tolist()}
            if not ok:
                diag["reason"] = _failure_reason(G, self, ho_c, info)
            _WORKER["last"] = diag
        elif not ok:
            _WORKER.setdefault("last", {})["reason"] = "pregrasp filter (hand could not back off 4 cm)"
        return ok, ho_c

    G.GraspFilter.forward = forward


def _failure_reason(G, flt, ho_c, info) -> str:
    cfg = flt.cfg
    if "limit" in cfg and cfg.limit and not flt.sim_env.check_qpos_limit(cfg.limit.thre):
        return "joint limit"
    _, hh = flt.sim_env.get_contacts(cfg.contact.thre if "contact" in cfg else None)
    if len(hh["dist"]) and min(hh["dist"]) < cfg.collision.hh_thre:
        return f"hand-hand penetration {1000 * min(hh['dist']):.1f} mm"
    if len(ho_c["dist"]) and min(ho_c["dist"]) < cfg.collision.ho_thre:
        return f"hand-object penetration {1000 * min(ho_c['dist']):.1f} mm"
    if len(ho_c["dist"]) == 0:
        return "no contact"
    touched = set(ho_c["bn1"])
    missing = [g for g in info["required_cbody"] if not touched.intersection(g)]
    if missing:
        return f"required bodies not touching: {missing}"
    from dexonomy.qp.qp_single import ContactQP

    _, err = ContactQP(miu_coef=cfg.qp.miu_coef).solve(ho_c["pos"], ho_c["normal"], info["ext_wrench"],
                                                       info["ext_center"])
    return f"force-closure QP error {float(err):.4f} (> {cfg.qp.thre})"


def _evaluate(grasp_path: str, eval_cfg: dict) -> bool:
    """Dexonomy's MuJoCo evaluation (op=eval, force closure), returning success."""
    from dexonomy.sim import HandCfg, MuJoCo_EvalCfg, MuJoCo_EvalEnv
    from dexonomy.util.file_util import load_json, load_scene_cfg
    from dexonomy.util.traj_util import get_planner

    data = np.load(grasp_path, allow_pickle=True).item()
    scene_cfg = load_scene_cfg(data["scene_path"])
    for o_cfg in scene_cfg["scene"].values():
        if o_cfg["type"] == "rigid_object":
            info = load_json(o_cfg["info_path"])
            coef = info["mass"] / (info["density"] * info["scale"] ** 3)
            o_cfg["density"] = eval_cfg["obj_mass"] / (coef * np.prod(o_cfg["scale"]))
    op = eval_cfg["op"]
    env = MuJoCo_EvalEnv(hand_cfg=HandCfg(eval_cfg["hand"]["xml_path"], freejoint=True), scene_cfg=scene_cfg,
                         sim_cfg=MuJoCo_EvalCfg(miu_coef=list(op["miu_coef"])), debug_render=False,
                         debug_view=False, hard=op["hard"], lift=bool(op.get("lift", False)))
    planner = get_planner(scene_cfg["task"])
    ctrl, ctrl_type, ext_dir, target = planner.plan_trajectory(
        np.copy(env.get_active_obj_pose()), data["pregrasp_qpos"], data["grasp_qpos"], data["squeeze_qpos"], None)
    ok, _, _ = env.eval_fc(ctrl, ctrl_type, ext_dir, target, op["trans_thre"], op["rot_thre"])
    _WORKER["eval_normal_n"] = getattr(env, "squeeze_normal_n", None)
    return bool(ok)


def _run_one(task: tuple) -> dict:
    """GraspADMM (Dexonomy's own worker) + eval for one init record."""
    record_path, grasp_cfg, eval_cfg = task
    G = _WORKER["G"]
    _WORKER.pop("last", None)
    started = time.perf_counter()
    param = (record_path, grasp_cfg, _WORKER["gpu"]) if _WORKER["device"] == "cuda" else (record_path, grasp_cfg)
    G._single_grasp_impl_body(param)
    grasp_path = record_path.replace(grasp_cfg["init_dir"], grasp_cfg["grasp_dir"])
    out = {"record": record_path, "admm_seconds": time.perf_counter() - started, "diag": _WORKER.get("last", {})}
    out["passed_admm"] = os.path.isfile(grasp_path)
    if out["passed_admm"]:
        t0 = time.perf_counter()
        out["passed_eval"] = _evaluate(grasp_path, eval_cfg)
        out["eval_normal_n"] = _WORKER.pop("eval_normal_n", None)
        out["eval_seconds"] = time.perf_counter() - t0
        out["grasp_path"] = grasp_path
    else:
        out["passed_eval"] = False
    return out


def _warm(_):
    time.sleep(0.5)  # keep tasks overlapping so every worker process starts now
    return os.getpid()


# ----------------------------------------------------------------- optimiser
class GraspOptimizer:
    """Persistent worker pool + config for repeated ``optimize`` calls."""

    def __init__(self, hand: str = "wuji", device: str = "cpu", workers: int = 8, gpu_id: int = 0,
                 steps: int = 300, work_dir: str | Path | None = None, plane_margin: float | None = 0.005):
        from dexonomy.util.demo_init import HandKit

        self.hand = hand
        self.device = device
        self.steps = steps
        self.plane_margin = plane_margin
        self.work_dir = Path(work_dir or tempfile.mkdtemp(prefix="dexonomy_optimize_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.kit = HandKit(REPO_ROOT / "assets" / "hand" / hand, "right" if hand == "wuji" else "left")
        self._cfgs = {}
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                        initializer=_worker_init, initargs=(device, gpu_id))
        list(self.pool.map(_warm, range(workers)))
        self.calls = 0

    def _cfg(self, prior: dict | None):
        key = json.dumps(prior, sort_keys=True)
        if key not in self._cfgs:
            self._cfgs[key] = compose_cfgs(self.hand, self.work_dir / "runs" / str(len(self._cfgs)), self.device,
                                           self.steps, prior, self.plane_margin)
        return self._cfgs[key]

    def optimize(self, object_mesh, T_world_object, table_z, T_world_r_wrist_init, joints_init, n: int = 20,
                 regularise=False, seed: int = 0, trans_sigma: float = 0.005, rot_sigma_deg: float = 5.0,
                 joint_sigma: float = 0.05, near: float = 0.02, far: float = 0.10,
                 rule: str = "per_digit", pieces: str = "parts", keep_files: bool = False,
                 ceiling_z: float | None = None, squeeze_force_n: float | None = None,
                 object_mass_kg: float | None = None, lift_test: bool = False,
                 trans_thre: float | None = None, rot_thre: float | None = None) -> list[dict]:
        """Refine ``n`` copies of the given hand pose; copy 0 is the pose itself.

        ``object_mesh``: path, trimesh or (vertices, faces) in the object frame
        [m]; ``T_world_object`` and ``T_world_r_wrist_init``: 4x4; ``table_z``:
        height of a horizontal table plane or None (floating object);
        ``joints_init``: dict by joint name (with or without ``r_``) or 20
        values in right.xml order; ``regularise``: False, True (DEFAULT_PRIOR)
        or a dict of ``prior_*`` stiffnesses.

        Returns one dict per copy: ``passed_admm`` / ``passed_eval``,
        ``T_world_r_wrist`` and ``joints`` (with ``squeeze_joints``,
        ``pregrasp`` poses, ``contacts``, ``change_from_init``) when GraspADMM
        accepted the grasp, else ``reason`` and the rejected pose.
        """
        import shutil

        import trimesh

        from dexonomy.util.demo_init import (build_object, init_record, jitter, matrix_from_pose7, pose7_from_matrix,
                                             pose_change)

        t_start = time.perf_counter()
        self.calls += 1
        if isinstance(object_mesh, (str, Path)):
            mesh = trimesh.load(str(object_mesh), force="mesh", process=False)
        elif isinstance(object_mesh, trimesh.Trimesh):
            mesh = object_mesh
        else:
            mesh = trimesh.Trimesh(*object_mesh, process=False)
        T_obj = np.asarray(T_world_object, dtype=np.float64)
        digest = hashlib.sha1(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes()
                              + T_obj.tobytes() + f"{table_z}{pieces}{ceiling_z}".encode()).hexdigest()[:12]
        name = f"obj_{digest}"
        obj = build_object(mesh, name, self.work_dir / "objects", T_world_object=T_obj, table_z=table_z, ceiling_z=ceiling_z,
                           pieces=pieces)
        prior = None
        if regularise:
            prior = dict(DEFAULT_PRIOR) if regularise is True else dict(regularise)
        grasp_cfg, eval_cfg = self._cfg(prior)
        if squeeze_force_n:  # this object's squeeze force (the cached config left as it is)
            import copy

            grasp_cfg = copy.deepcopy(grasp_cfg)
            grasp_cfg["op"]["grasp"]["filter"]["qp"]["squeeze_force_n"] = float(squeeze_force_n)
        # the eval of this object (the cached config left as it is): its own mass (else op=eval's obj_mass, 0.1 kg),
        # tested as lifted (MuJoCo_EvalEnv lift: no plane under it, its weight with each push), the caller's thresholds
        if object_mass_kg or lift_test or trans_thre is not None or rot_thre is not None:
            import copy

            eval_cfg = copy.deepcopy(eval_cfg)
            if object_mass_kg:
                eval_cfg["obj_mass"] = float(object_mass_kg)
            eval_cfg["op"]["lift"] = bool(lift_test)
            if trans_thre is not None:
                eval_cfg["op"]["trans_thre"] = float(trans_thre)
            if rot_thre is not None:
                eval_cfg["op"]["rot_thre"] = float(rot_thre)
        T0 = np.asarray(T_world_r_wrist_init, dtype=np.float64)
        q_raw = (self.kit.joints_from_named(joints_init) if isinstance(joints_init, dict)
                 else np.asarray(joints_init, dtype=np.float64))
        q0, dq0 = self.kit.clamp(q_raw)
        base = np.concatenate([pose7_from_matrix(T0), q0])
        rng = np.random.default_rng(seed)
        tasks, inits = [], []
        call = f"call{self.calls:05d}"
        rec_dir = Path(grasp_cfg["init_dir"]) / call / obj["scene_id"]
        rec_dir.mkdir(parents=True, exist_ok=True)
        for k in range(n):
            T, q = (T0, q0) if k == 0 else jitter(T0, q0, rng, trans_sigma, rot_sigma_deg, joint_sigma)
            q, _ = self.kit.clamp(q)
            rec, cs = init_record(self.kit, obj, T, q, call, prior_qpos=base, near=near, far=far, rule=rule)
            path = rec_dir / f"{k}_grasp.npy"
            np.save(path, rec)
            tasks.append((str(path), grasp_cfg, eval_cfg))
            inits.append((T, q, cs))
        t_prep = time.perf_counter() - t_start
        outs = list(self.pool.map(_run_one, tasks))
        results = []
        for k, (o, (T_init, q_init, cs)) in enumerate(zip(outs, inits)):
            r = {"copy": k, "passed_admm": o["passed_admm"], "passed_eval": o["passed_eval"],
                 "eval_normal_n": o.get("eval_normal_n"),
                 "init_contacts": list(cs.hand_cbody), "admm_seconds": round(o["admm_seconds"], 3)}
            if o["passed_admm"]:
                g = np.load(o["grasp_path"], allow_pickle=True).item()
                qpos = np.asarray(g["grasp_qpos"][0], dtype=np.float64)
                T = matrix_from_pose7(qpos[:7])
                r.update(T_world_r_wrist=T.tolist(), joints=self.kit.named_joints(qpos[7:]),
                         squeeze_joints=self.kit.named_joints(np.asarray(g["squeeze_qpos"][0])[7:]),
                         pregrasp=[{"T_world_r_wrist": matrix_from_pose7(p[:7]).tolist(),
                                    "joints": self.kit.named_joints(p[7:])}
                                   for p in np.asarray(g["pregrasp_qpos"], dtype=np.float64)],
                         contacts=sorted(set(g["ho_c"]["bn1"])), n_contacts=int(len(g["ho_c"]["dist"])))
            else:
                diag = o["diag"]
                r["reason"] = diag.get("reason", "unknown")
                if "final_qpos" in diag:
                    qpos = np.asarray(diag["final_qpos"], dtype=np.float64)
                    r["rejected_T_world_r_wrist"] = matrix_from_pose7(qpos[:7]).tolist()
                    r["rejected_joints"] = self.kit.named_joints(qpos[7:])
            if o["passed_admm"]:
                dt, dr = pose_change(T0, T)
                r["change_from_init"] = {"wrist_mm": round(1000 * dt, 2), "wrist_deg": round(dr, 2),
                                         "joint_max_rad": round(float(np.abs(qpos[7:] - q0).max()), 4)}
            results.append(r)
        if not keep_files:
            # Only this call's own records and outputs, below this optimiser's work dir.
            for root in (grasp_cfg["init_dir"], grasp_cfg["grasp_dir"]):
                shutil.rmtree(Path(root) / call, ignore_errors=True)
        self.last_timing = {"prepare_seconds": round(t_prep, 3),
                            "total_seconds": round(time.perf_counter() - t_start, 3),
                            "clamp_max_abs_rad": round(float(np.abs(dq0).max()), 4)}
        return results

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


_DEFAULT: GraspOptimizer | None = None


def optimize_grasps(object_mesh, T_world_object, table_z, T_world_r_wrist_init, joints_init, n: int = 20,
                    regularise=False, **options) -> list[dict]:
    """Module-level convenience wrapper around a lazily created GraspOptimizer.

    ``options`` may contain GraspOptimizer arguments (device, workers, gpu_id,
    steps, work_dir, plane_margin; used when the optimiser is first created)
    and ``optimize`` arguments (seed, jitter sigmas, near, far).
    """
    global _DEFAULT
    ctor = {k: options.pop(k) for k in list(options) if k in
            ("hand", "device", "workers", "gpu_id", "steps", "work_dir", "plane_margin")}
    if _DEFAULT is None:
        _DEFAULT = GraspOptimizer(**ctor)
    return _DEFAULT.optimize(object_mesh, T_world_object, table_z, T_world_r_wrist_init, joints_init, n=n,
                             regularise=regularise, **options)


def _from_request(req: dict) -> dict:
    out = dict(req)
    for key in ("T_world_object", "T_world_r_wrist_init"):
        out[key] = np.asarray(req[key], dtype=np.float64)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--request", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--serve", action="store_true", help="one JSON request per stdin line, one reply per line")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--hand", default="wuji", help="wuji (right) or wuji_left")
    args = parser.parse_args(argv)
    opt = GraspOptimizer(hand=args.hand, device=args.device, workers=args.workers, steps=args.steps,
                         work_dir=args.work_dir)
    try:
        if args.serve:
            for line in sys.stdin:
                if not line.strip():
                    continue
                try:
                    res = opt.optimize(**_from_request(json.loads(line)))
                    reply = {"ok": True, "results": res, "timing": opt.last_timing}
                except Exception:
                    reply = {"ok": False, "error": traceback.format_exc()}
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
        else:
            res = opt.optimize(**_from_request(json.loads(args.request.read_text())))
            args.out.write_text(json.dumps({"results": res, "timing": opt.last_timing}, indent=1))
    finally:
        opt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
