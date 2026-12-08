import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools.production import run_epoch_pipeline


class EpochPipelinePackedInitStageTest(unittest.TestCase):
    def make_layout(self, root: Path, *, templates=3, records=4):
        run_root = root / "run"
        epoch_root = run_root / "epochs" / "epoch_00"
        init_root = epoch_root / "init_data"
        template_dir = root / "original-templates"
        template_dir.mkdir(parents=True)
        expected = {}
        for template_index in range(templates):
            for record_index in range(records):
                relative = Path(
                    f"template-{template_index:02d}/scene-{record_index % 2}/"
                    f"{record_index:03d}.npy"
                )
                path = init_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = (
                    f"exact-init-{template_index}-{record_index}".encode("ascii")
                )
                path.write_bytes(payload)
                expected[relative.as_posix()] = payload
        return run_root, epoch_root, init_root, template_dir, expected

    def build(self, epoch_root, run_root, template_dir, **kwargs):
        return run_epoch_pipeline._build_epoch_packed_init_dataset(
            epoch_root=epoch_root,
            run_root=run_root,
            template_dir=template_dir,
            **kwargs,
        )

    def test_build_is_exact_fixed_chunk_restart_safe_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, expected = (
                self.make_layout(root, templates=3, records=4)
            )
            manifest_path = self.build(epoch_root, run_root, template_dir)
            self.assertEqual(
                manifest_path,
                (epoch_root / "packed_init_data" / "manifest.json").resolve(),
            )
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["chunk_records"], 8192)
            self.assertEqual(manifest["record_count"], len(expected))
            self.assertEqual(manifest["bundle_count"], 3)

            dataset = run_epoch_pipeline.ExactNpyDataset(manifest_path)
            self.assertEqual(dict(dataset.iter_raw()), expected)
            source_manifest_path = (
                manifest_path.parent / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST
            )
            source_manifest = json.loads(source_manifest_path.read_text())
            self.assertEqual(source_manifest["source"]["record_count"], len(expected))
            self.assertEqual(
                source_manifest["source"]["root"],
                str((epoch_root / "init_data").resolve()),
            )
            self.assertEqual(len(source_manifest["source"]["sha256"]), 64)
            self.assertEqual(
                source_manifest["dataset"]["manifest_sha256"],
                run_epoch_pipeline._sha256(manifest_path),
            )
            self.assertTrue(
                source_manifest["deep_verification"]["source_byte_equal"]
            )

            committed_paths = [
                manifest_path,
                source_manifest_path,
                *sorted((manifest_path.parent / "bundles").glob("*.dxnp")),
            ]
            committed = {
                path: (path.stat().st_ino, path.read_bytes()) for path in committed_paths
            }
            with mock.patch.object(
                run_epoch_pipeline.ExactNpyDataset,
                "iter_raw",
                side_effect=AssertionError("committed resume rehashed payload"),
            ):
                resumed_path = self.build(epoch_root, run_root, template_dir)
            self.assertEqual(resumed_path, manifest_path)
            self.assertEqual(
                committed,
                {
                    path: (path.stat().st_ino, path.read_bytes())
                    for path in committed_paths
                },
            )

    def test_interrupted_bundle_commit_resumes_without_replacing_commits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, expected = (
                self.make_layout(root, templates=3, records=3)
            )
            injected = False

            def fault(point, context):
                nonlocal injected
                if point == "dataset_after_bundle_commit" and not injected:
                    injected = True
                    raise RuntimeError(f"fault after {context['bundle_ordinal']}")

            with self.assertRaisesRegex(RuntimeError, "fault after"):
                self.build(
                    epoch_root,
                    run_root,
                    template_dir,
                    fault_injector=fault,
                )
            packed_root = epoch_root / "packed_init_data"
            committed_bundle = next((packed_root / "bundles").glob("*.dxnp"))
            committed_identity = (
                committed_bundle.stat().st_ino,
                committed_bundle.read_bytes(),
            )
            self.assertFalse((packed_root / "manifest.json").exists())
            self.assertFalse(
                (packed_root / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST).exists()
            )

            manifest_path = self.build(epoch_root, run_root, template_dir)
            self.assertEqual(
                committed_identity,
                (committed_bundle.stat().st_ino, committed_bundle.read_bytes()),
            )
            self.assertEqual(
                dict(run_epoch_pipeline.ExactNpyDataset(manifest_path).iter_raw()),
                expected,
            )

    def test_rejects_source_symlink_extra_and_committed_source_changes(self):
        with self.subTest("symlink"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, init_root, template_dir, _expected = self.make_layout(root)
            (init_root / "template-00" / "linked.npy").symlink_to(
                init_root / "template-00" / "scene-0" / "000.npy"
            )
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "symlink"):
                self.build(epoch_root, run_root, template_dir)

        with self.subTest("extra-file"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, init_root, template_dir, _expected = self.make_layout(root)
            (init_root / "unexpected.txt").write_text("extra")
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "extra file"):
                self.build(epoch_root, run_root, template_dir)

        with self.subTest("source-missing-after-commit"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            committed = {
                path: (path.stat().st_ino, path.read_bytes())
                for path in [
                    manifest_path,
                    manifest_path.parent / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST,
                    *sorted((manifest_path.parent / "bundles").glob("*.dxnp")),
                ]
            }
            next(init_root.rglob("*.npy")).unlink()
            self.assertEqual(self.build(epoch_root, run_root, template_dir), manifest_path)
            self.assertEqual(
                committed,
                {
                    path: (path.stat().st_ino, path.read_bytes())
                    for path in committed
                },
            )

        with self.subTest("source-extra-after-commit"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            committed = {
                path: (path.stat().st_ino, path.read_bytes())
                for path in [
                    manifest_path,
                    manifest_path.parent / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST,
                    *sorted((manifest_path.parent / "bundles").glob("*.dxnp")),
                ]
            }
            extra = init_root / "template-99" / "scene" / "extra.npy"
            extra.parent.mkdir(parents=True)
            extra.write_bytes(b"new record")
            self.assertEqual(self.build(epoch_root, run_root, template_dir), manifest_path)
            self.assertEqual(
                committed,
                {
                    path: (path.stat().st_ino, path.read_bytes())
                    for path in committed
                },
            )

    def test_rejects_protected_symlink_missing_and_extra_output_targets(self):
        with self.subTest("protected-run-root-target"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            protected = epoch_root / "packed_init_data"
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "cannot target"):
                self.build(epoch_root, protected, template_dir)

        with self.subTest("protected-template-target"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, _template_dir, _expected = self.make_layout(root)
            protected = epoch_root / "packed_init_data"
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "cannot target"):
                self.build(epoch_root, run_root, protected)

        with self.subTest("original-template-input"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, init_root, _template_dir, _expected = self.make_layout(root)
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "original template directory"
            ):
                self.build(epoch_root, run_root, init_root)

        with self.subTest("symlink-output"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            elsewhere = root / "elsewhere"
            elsewhere.mkdir()
            (epoch_root / "packed_init_data").symlink_to(elsewhere)
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "symlink"):
                self.build(epoch_root, run_root, template_dir)

        with self.subTest("extra-output"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            packed_root = epoch_root / "packed_init_data"
            packed_root.mkdir()
            (packed_root / "foreign.file").write_text("do not overwrite")
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "extra entry"):
                self.build(epoch_root, run_root, template_dir)

        with self.subTest("missing-bundle"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            next((manifest_path.parent / "bundles").glob("*.dxnp")).unlink()
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "bundle set"):
                self.build(epoch_root, run_root, template_dir)

        with self.subTest("same-size-index-corruption"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            bundle = next((manifest_path.parent / "bundles").glob("*.dxnp"))
            corrupted = bytearray(bundle.read_bytes())
            corrupted[-1] ^= 1
            bundle.write_bytes(corrupted)
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "invalid committed packed init"
            ):
                self.build(epoch_root, run_root, template_dir)
            self.assertEqual(bundle.read_bytes(), bytes(corrupted))

    def test_source_manifest_conflict_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            source_manifest = (
                manifest_path.parent / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST
            )
            conflict = b'{"conflict":true}\n'
            source_manifest.write_bytes(conflict)
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "source content identity"
            ):
                self.build(epoch_root, run_root, template_dir)
            self.assertEqual(source_manifest.read_bytes(), conflict)

    def test_sigkill_temporaries_are_recovered_only_for_strict_owned_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            packed_root = manifest_path.parent
            root_tmp = packed_root / ".source-manifest.json.killed123.tmp"
            bundle_tmp = (
                packed_root / "bundles" / ".bundle-000000.dxnp.killed123.tmp"
            )
            root_tmp.write_bytes(b"uncommitted-json")
            bundle_tmp.write_bytes(b"uncommitted-bundle")
            committed = {
                path: (path.stat().st_ino, path.read_bytes())
                for path in [
                    manifest_path,
                    packed_root / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST,
                    *sorted((packed_root / "bundles").glob("*.dxnp")),
                ]
            }
            self.assertEqual(self.build(epoch_root, run_root, template_dir), manifest_path)
            self.assertFalse(root_tmp.exists())
            self.assertFalse(bundle_tmp.exists())
            self.assertEqual(
                committed,
                {
                    path: (path.stat().st_ino, path.read_bytes())
                    for path in committed
                },
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root, epoch_root, _init_root, template_dir, _expected = self.make_layout(root)
            manifest_path = self.build(epoch_root, run_root, template_dir)
            protected = root / "protected"
            protected.write_bytes(b"do-not-touch")
            unsafe_tmp = manifest_path.parent / ".manifest.json.killed123.tmp"
            unsafe_tmp.symlink_to(protected)
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "temporary is unsafe"
            ):
                self.build(epoch_root, run_root, template_dir)
            self.assertTrue(unsafe_tmp.is_symlink())
            self.assertEqual(protected.read_bytes(), b"do-not-touch")


if __name__ == "__main__":
    unittest.main()
