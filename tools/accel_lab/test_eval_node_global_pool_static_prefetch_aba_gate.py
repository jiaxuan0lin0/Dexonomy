import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from tools.accel_lab import eval_node_global_pool_static_prefetch_aba_gate as gate


class EvalNodeGlobalPoolStaticPrefetchAbaGateTest(unittest.TestCase):
    def test_xml_dependency_parser_resolves_mesh_include_and_urdf_filename(self) -> None:
        with tempfile.TemporaryDirectory(dir=gate.REPO_ROOT) as raw_root:
            root = Path(raw_root)
            (root / "meshes").mkdir()
            (root / "textures").mkdir()
            for path in (
                root / "child.xml",
                root / "meshes/a.obj",
                root / "textures/a.png",
                root / "robot.obj",
            ):
                path.write_bytes(b"x")
            raw = b"""<mujoco><compiler meshdir="meshes" texturedir="textures"/>
              <include file="child.xml"/><asset>
              <mesh file="a.obj"/><texture file="a.png"/></asset>
              <mesh filename="robot.obj"/></mujoco>"""
            found = {
                (path.relative_to(root).as_posix(), role)
                for path, role in gate._xml_dependencies(root / "main.xml", raw)
            }
            self.assertEqual(
                found,
                {
                    ("child.xml", "xml_include"),
                    ("meshes/a.obj", "mesh"),
                    ("textures/a.png", "texture"),
                    ("robot.obj", "urdf_mesh"),
                },
            )

    def test_obj_and_mtl_dependency_parsers(self) -> None:
        with tempfile.TemporaryDirectory(dir=gate.REPO_ROOT) as raw_root:
            root = Path(raw_root)
            (root / "a.mtl").write_text("map_Kd texture.png\n", encoding="utf-8")
            (root / "texture.png").write_bytes(b"png")
            obj = gate._obj_dependencies(root / "a.obj", b"mtllib a.mtl\n")
            self.assertEqual(obj, [(root / "a.mtl", "obj_material")])
            mtl = gate._mtl_dependencies(root / "a.mtl", b"map_Kd texture.png\n")
            self.assertEqual(mtl, [(root / "texture.png", "material_texture")])

    def test_manifest_stat_and_full_sha_verification_detect_changes(self) -> None:
        with tempfile.TemporaryDirectory(dir=gate.REPO_ROOT) as raw_root:
            path = Path(raw_root) / "asset.bin"
            path.write_bytes(b"abc")
            stat = path.stat()
            manifest = {
                "entries": [
                    {
                        "path": str(path),
                        "size": 3,
                        "sha256": hashlib.sha256(b"abc").hexdigest(),
                        "stat": {
                            "device": stat.st_dev,
                            "inode": stat.st_ino,
                            "size": stat.st_size,
                            "mtime_ns": stat.st_mtime_ns,
                        },
                    }
                ]
            }
            self.assertTrue(
                gate.verify_prefetch_manifest(manifest, full_sha256=True)[
                    "all_unchanged"
                ]
            )
            path.write_bytes(b"abcd")
            with self.assertRaisesRegex(gate.GateError, "stat changed"):
                gate.verify_prefetch_manifest(manifest, full_sha256=False)

    def test_path_value_discovery_is_recursive_and_only_path_keys(self) -> None:
        node = {
            "scene": {
                "a": {
                    "xml_path": "a.xml",
                    "nested": [{"info_path": "i.json"}],
                    "name": "not-a-path",
                }
            }
        }
        self.assertEqual(
            gate._iter_path_values(node), ["a.xml", "i.json"]
        )

    def test_twenty_percent_cap_is_fixed_and_prefetch_has_no_worker_option(self) -> None:
        self.assertEqual(gate.MAXIMUM_A_DRIFT, 0.20)
        parser = gate._build_parser()
        options = {
            option
            for action in parser._actions
            for option in action.option_strings
        }
        self.assertNotIn("--max-a-drift", options)
        self.assertNotIn("--prefetch-workers", options)

    def test_output_guard_is_fresh_lab_only(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "must be fresh under"):
            gate.validate_fresh_run_root(gate.REPO_ROOT / "output/production/x")
        with self.assertRaisesRegex(gate.GateError, "must be a child"):
            gate.validate_fresh_run_root(gate.SAFE_OUTPUT_ROOT)
        fresh = gate.SAFE_OUTPUT_ROOT / f"unit-{uuid.uuid4().hex}"
        self.assertEqual(gate.validate_fresh_run_root(fresh), fresh.resolve())
        self.assertFalse(fresh.exists())

    def test_source_has_no_eval_warmup_slurm_or_git_action(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertIn("prefetch_executes_evaluator", source)
        self.assertIn("prefetch_worker_count", source)
        self.assertIn("plan_frozen_before_prefetch", source)
        self.assertIn("cold_failure_evidence", source)
        self.assertNotIn("warmup_a0", source)
        self.assertNotIn("sbatch", source)
        self.assertNotIn("srun", source)
        self.assertNotIn("git ", source)


if __name__ == "__main__":
    unittest.main()
