import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dexonomy.util.eval_result_bundle import (
    EligibleTemplateManifest,
    EvalCommitBuilder,
    EvalCommitReader,
    EvalResultError,
    create_eligible_template_manifest,
    process_result_bundle_for_eval,
    template_eligible,
)
from dexonomy.util.grasp_result_bundle import (
    GraspResultBundleReader,
    process_input_bundle,
)
from dexonomy.util.template_catalog import TemplateCatalogReader
from tools.production.exact_npy_dataset import DATASET_MANIFEST, build_dataset
from tools.production.template_catalog import (
    publish_template_epoch,
    publish_template_epoch_from_eligible_manifest,
)


CONFIG_ID = "a" * 64


class OneShotFault:
    def __init__(self, point):
        self.point = point
        self.triggered = False

    def __call__(self, point, _context):
        if not self.triggered and point == self.point:
            self.triggered = True
            raise RuntimeError(f"injected at {point}")


class FatalEvalError(BaseException):
    pass


class EvalResultBundleTest(unittest.TestCase):
    def make_dataset(self, root, count=7, chunk_records=3):
        source = root / "source"
        for index in range(count):
            path = (
                source
                / f"template-{index % 2}"
                / f"scene-{index % 3}"
                / f"{index:03d}_grasp.npy"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(
                path,
                {
                    "index": np.array([index], dtype=np.int32),
                    "n_evo": np.array([index % 4], dtype=np.float32),
                    "qpos": np.arange(6, dtype=np.float32) + index,
                },
            )
        dataset_root = root / "input"
        manifest = build_dataset(source, dataset_root, chunk_records=chunk_records)
        return dataset_root / DATASET_MANIFEST, manifest

    @staticmethod
    def result_value(input_value):
        index = int(input_value["index"][0])
        return {
            "index": input_value["index"].copy(),
            "n_evo": input_value["n_evo"].copy(),
            "grasp_qpos": np.arange(10, dtype=np.float32) + index,
        }

    def make_results(self, storage, manifest, *, omit_indices=()):
        pairs = []
        expected_outputs = {}
        for bundle_entry in manifest["bundles"]:
            input_bundle = storage / "input" / bundle_entry["path"]
            result_path = storage / "results" / f"result-{bundle_entry['ordinal']:06d}.dxgr"

            def processor(logical_path, value):
                index = int(value["index"][0])
                if index in omit_indices:
                    return None
                result = self.result_value(value)
                expected_outputs[logical_path] = result
                return result

            process_input_bundle(input_bundle, result_path, processor)
            pairs.append((input_bundle, result_path))
        return pairs, expected_outputs

    def test_eval_commit_matches_original_success_and_template_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            _input_manifest, manifest = self.make_dataset(storage, count=7, chunk_records=7)
            pairs, _ = self.make_results(storage, manifest, omit_indices=(5,))

            def evaluator(_ref, data):
                return int(data["index"][0]) not in (1, 4)

            summaries = []
            eval_pairs = []
            eligible_indices = set()
            for input_bundle, result_path in pairs:
                ordinal = int(result_path.stem.rsplit("-", 1)[1])
                eval_path = storage / "eval" / f"eval-{ordinal:06d}.json"
                summaries.append(
                    process_result_bundle_for_eval(
                        result_path,
                        eval_path,
                        evaluator,
                        eval_config_id=CONFIG_ID,
                        template_updates_enabled=True,
                        tmpl_max_evo=2,
                    )
                )
                reader = EvalCommitReader(eval_path)
                reader.validate_against_result(
                    result_path,
                    eval_config_id=CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=2,
                )
                with GraspResultBundleReader(result_path) as results:
                    eligible_indices.update(
                        int(results.load_dict(ref)["index"][0])
                        for ref in reader.eligible_refs(result_path)
                    )
                eval_pairs.append((input_bundle, result_path, eval_path))

            # Aggregate semantics are independent of how the input writer
            # partitions templates into bundles. Index 5 is a normal grasp
            # no-output; eval failures are 1 and 4; eligible successes are
            # 0, 2, and 6.
            self.assertEqual(
                sum(item["result_output_count"] for item in summaries), 6
            )
            self.assertEqual(sum(item["eval_success_count"] for item in summaries), 4)
            self.assertEqual(sum(item["eval_failure_count"] for item in summaries), 2)
            self.assertEqual(sum(item["eligible_count"] for item in summaries), 3)
            self.assertEqual(eligible_indices, {0, 2, 6})

            _input_bundle, result_path, eval_path = eval_pairs[0]
            calls = 0

            def must_not_run(*_args):
                nonlocal calls
                calls += 1
                raise AssertionError("resume reran evaluator")

            resumed = process_result_bundle_for_eval(
                result_path,
                eval_path,
                must_not_run,
                eval_config_id=CONFIG_ID,
                template_updates_enabled=True,
                tmpl_max_evo=2,
                resume=True,
            )
            self.assertTrue(resumed["resumed"])
            self.assertEqual(calls, 0)
            with self.assertRaisesRegex(EvalResultError, "config ID mismatch"):
                process_result_bundle_for_eval(
                    result_path,
                    eval_path,
                    must_not_run,
                    eval_config_id="b" * 64,
                    template_updates_enabled=True,
                    tmpl_max_evo=2,
                    resume=True,
                )

    def test_eligible_manifest_publishes_byte_identical_catalog_and_crash_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            storage = work / "storage"
            input_manifest, manifest = self.make_dataset(
                storage, count=7, chunk_records=3
            )
            result_pairs, _ = self.make_results(
                storage, manifest, omit_indices=(5,)
            )
            result_eval_pairs = []
            for _input_bundle, result_path in result_pairs:
                ordinal = int(result_path.stem.rsplit("-", 1)[1])
                eval_path = storage / "eval" / f"eval-{ordinal:06d}.json"
                process_result_bundle_for_eval(
                    result_path,
                    eval_path,
                    lambda _ref, _data: True,
                    eval_config_id=CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=2,
                )
                result_eval_pairs.append((result_path, eval_path))
            eligible_path = storage / "eligible.json"
            eligible_commit = create_eligible_template_manifest(
                input_manifest,
                result_eval_pairs,
                eligible_path,
            )
            eligible = EligibleTemplateManifest(eligible_path)
            raw_records = list(eligible.iter_raw())
            self.assertEqual(len(raw_records), eligible_commit["eligible_count"])

            ingress = work / "legacy-ingress"
            legacy_records = []
            for logical_path, payload in raw_records:
                path = ingress / logical_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                legacy_records.append((logical_path, path))
            legacy_catalog = publish_template_epoch(
                work / "legacy-catalog",
                0,
                legacy_records,
                chunk_records=3,
            )
            direct_catalog = publish_template_epoch_from_eligible_manifest(
                work / "direct-catalog",
                0,
                eligible_path,
                chunk_records=3,
            )
            self.assertEqual(direct_catalog.read_bytes(), legacy_catalog.read_bytes())
            legacy_bundles = sorted(
                (work / "legacy-catalog" / "bundles" / "epoch-000000").glob(
                    "*.dxnp"
                )
            )
            direct_bundles = sorted(
                (work / "direct-catalog" / "bundles" / "epoch-000000").glob(
                    "*.dxnp"
                )
            )
            self.assertEqual(
                [path.read_bytes() for path in direct_bundles],
                [path.read_bytes() for path in legacy_bundles],
            )
            with TemplateCatalogReader(direct_catalog) as reader:
                self.assertEqual(
                    list(reader.iter_logical_paths()),
                    [logical_path for logical_path, _payload in raw_records],
                )
                self.assertEqual(
                    [reader.read_raw(ref) for ref in reader.iter_refs()],
                    [payload for _logical_path, payload in raw_records],
                )

            for point in ("after_bundle_publish", "after_catalog_publish"):
                with self.subTest(point=point):
                    crash_root = work / f"crash-{point}"
                    fault = OneShotFault(point)
                    with self.assertRaisesRegex(RuntimeError, point):
                        publish_template_epoch_from_eligible_manifest(
                            crash_root,
                            0,
                            eligible_path,
                            chunk_records=3,
                            fault_injector=fault,
                        )
                    if point == "after_bundle_publish":
                        # Model a process-level SIGKILL that strands a private
                        # unpublished writer temporary.
                        orphan = (
                            crash_root
                            / "bundles"
                            / "epoch-000000"
                            / ".bundle-000001.dxnp.dead.tmp"
                        )
                        orphan.write_bytes(b"unpublished")
                    recovered = publish_template_epoch_from_eligible_manifest(
                        crash_root,
                        0,
                        eligible_path,
                        chunk_records=3,
                    )
                    self.assertEqual(recovered.read_bytes(), direct_catalog.read_bytes())
                    recovered_bundles = sorted(
                        (crash_root / "bundles" / "epoch-000000").glob("*.dxnp")
                    )
                    self.assertEqual(
                        [path.read_bytes() for path in recovered_bundles],
                        [path.read_bytes() for path in direct_bundles],
                    )

    def test_template_eligibility_preserves_scalar_array_semantics(self):
        self.assertTrue(
            template_eligible(
                {"n_evo": np.array([2], dtype=np.float32)},
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )
        )
        self.assertFalse(
            template_eligible(
                {"n_evo": np.array([3], dtype=np.float32)},
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )
        )
        self.assertFalse(
            template_eligible(
                {}, template_updates_enabled=False, tmpl_max_evo=2
            )
        )
        with self.assertRaisesRegex(EvalResultError, "no n_evo"):
            template_eligible(
                {}, template_updates_enabled=True, tmpl_max_evo=2
            )
        with self.assertRaisesRegex(EvalResultError, "cannot be compared"):
            template_eligible(
                {"n_evo": np.array([1, 2])},
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )

    def test_builder_rejects_missing_duplicate_unknown_and_invalid_subset(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            _input_manifest, manifest = self.make_dataset(storage, count=3, chunk_records=3)
            pairs, _ = self.make_results(storage, manifest)
            result_path = pairs[0][1]
            with GraspResultBundleReader(result_path) as reader:
                paths = [ref.logical_path for ref in reader.refs()]

            missing_path = storage / "missing.json"
            builder = EvalCommitBuilder(
                result_path,
                missing_path,
                eval_config_id=CONFIG_ID,
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )
            self.assertGreater(len(paths), 0)
            for logical_path in paths[:-1]:
                builder.add_outcome(
                    logical_path, success=True, eligible=False
                )
            with self.assertRaisesRegex(EvalResultError, "missing outcomes"):
                builder.commit()
            self.assertFalse(missing_path.exists())

            duplicate_path = storage / "duplicate.json"
            builder = EvalCommitBuilder(
                result_path,
                duplicate_path,
                eval_config_id=CONFIG_ID,
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )
            builder.add_outcome(paths[0], success=True, eligible=False)
            with self.assertRaisesRegex(EvalResultError, "duplicate"):
                builder.add_outcome(paths[0], success=True, eligible=False)
            with self.assertRaisesRegex(EvalResultError, "not in result"):
                builder.add_outcome("not/present.npy", success=True, eligible=False)
            self.assertFalse(duplicate_path.exists())

            subset_path = storage / "subset.json"
            builder = EvalCommitBuilder(
                result_path,
                subset_path,
                eval_config_id=CONFIG_ID,
                template_updates_enabled=True,
                tmpl_max_evo=2,
            )
            with self.assertRaisesRegex(EvalResultError, "unsuccessful"):
                builder.add_outcome(paths[0], success=False, eligible=True)
            self.assertFalse(subset_path.exists())

    def test_eval_exception_faults_corruption_and_no_overwrite(self):
        for exception in (RuntimeError("eval"), FatalEvalError("fatal")):
            with self.subTest(exception=type(exception).__name__), tempfile.TemporaryDirectory() as temporary:
                storage = Path(temporary)
                _manifest_path, manifest = self.make_dataset(storage, count=3, chunk_records=3)
                pairs, _ = self.make_results(storage, manifest)
                result_path = pairs[0][1]
                eval_path = storage / "exception.json"
                calls = 0

                def evaluator(*_args):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise exception
                    return True

                with self.assertRaises(type(exception)):
                    process_result_bundle_for_eval(
                        result_path,
                        eval_path,
                        evaluator,
                        eval_config_id=CONFIG_ID,
                        template_updates_enabled=True,
                        tmpl_max_evo=2,
                    )
                self.assertEqual(calls, 2)
                self.assertFalse(eval_path.exists())

        for point in ("eval_after_write", "eval_after_fsync", "eval_after_publish"):
            with self.subTest(point=point), tempfile.TemporaryDirectory() as temporary:
                storage = Path(temporary)
                _manifest_path, manifest = self.make_dataset(storage, count=3, chunk_records=3)
                pairs, _ = self.make_results(storage, manifest)
                result_path = pairs[0][1]
                eval_path = storage / "fault.json"
                fault = OneShotFault(point)
                with self.assertRaises(RuntimeError):
                    process_result_bundle_for_eval(
                        result_path,
                        eval_path,
                        lambda *_: True,
                        eval_config_id=CONFIG_ID,
                        template_updates_enabled=True,
                        tmpl_max_evo=2,
                        fault_injector=fault,
                    )
                self.assertTrue(fault.triggered)
                self.assertEqual(eval_path.exists(), point == "eval_after_publish")
                if point != "eval_after_publish":
                    process_result_bundle_for_eval(
                        result_path,
                        eval_path,
                        lambda *_: True,
                        eval_config_id=CONFIG_ID,
                        template_updates_enabled=True,
                        tmpl_max_evo=2,
                        resume=True,
                    )
                original = eval_path.read_bytes()
                with self.assertRaisesRegex(EvalResultError, "overwrite"):
                    process_result_bundle_for_eval(
                        result_path,
                        eval_path,
                        lambda *_: False,
                        eval_config_id=CONFIG_ID,
                        template_updates_enabled=True,
                        tmpl_max_evo=2,
                    )
                self.assertEqual(eval_path.read_bytes(), original)

                payload = json.loads(eval_path.read_text())
                payload["status_counts"]["eligible"] += 1
                eval_path.write_text(json.dumps(payload))
                with self.assertRaisesRegex(EvalResultError, "identity mismatch"):
                    EvalCommitReader(eval_path)

    def test_complete_bundle_manifest_streams_exact_eligible_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            input_manifest, manifest = self.make_dataset(storage, count=8, chunk_records=3)
            result_pairs, expected_outputs = self.make_results(
                storage, manifest, omit_indices=(3,)
            )
            result_eval_pairs = []
            expected_eligible = {}
            for input_bundle, result_path in result_pairs:
                ordinal = int(result_path.stem.rsplit("-", 1)[1])
                eval_path = storage / "eval" / f"eval-{ordinal:06d}.json"

                def evaluator(_ref, data):
                    index = int(data["index"][0])
                    success = index not in (1, 6)
                    if success and int(data["n_evo"][0]) <= 2:
                        expected_eligible[_ref.logical_path] = data
                    return success

                process_result_bundle_for_eval(
                    result_path,
                    eval_path,
                    evaluator,
                    eval_config_id=CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=2,
                )
                result_eval_pairs.append((result_path, eval_path))

            output = storage / "eligible.json"
            published = create_eligible_template_manifest(
                input_manifest,
                reversed(result_eval_pairs),
                output,
            )
            self.assertEqual(published["bundle_count"], manifest["bundle_count"])
            self.assertEqual(
                published["result_output_count"], len(expected_outputs)
            )
            self.assertEqual(
                published["eval_success_count"],
                sum(
                    int(value["index"][0]) not in (1, 6)
                    for value in expected_outputs.values()
                ),
            )
            self.assertEqual(published["eligible_count"], len(expected_eligible))
            manifest_reader = EligibleTemplateManifest(output)
            self.assertEqual(
                manifest_reader.summary()["eligible_manifest_id"],
                published["eligible_manifest_id"],
            )
            refs = list(manifest_reader.iter_refs())
            self.assertEqual([ref.logical_path for ref in refs], sorted(expected_eligible))
            loaded = dict(manifest_reader.iter_dicts())
            self.assertEqual(set(loaded), set(expected_eligible))
            for logical_path, expected in expected_eligible.items():
                np.testing.assert_array_equal(
                    loaded[logical_path]["grasp_qpos"], expected["grasp_qpos"]
                )
                self.assertIn(logical_path, expected_outputs)

            with self.assertRaisesRegex(EvalResultError, "overwrite"):
                create_eligible_template_manifest(
                    input_manifest, result_eval_pairs, output
                )

    def test_manifest_missing_duplicate_and_fault_injection(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            input_manifest, manifest = self.make_dataset(storage, count=5, chunk_records=2)
            result_pairs, _ = self.make_results(storage, manifest)
            pairs = []
            for input_bundle, result_path in result_pairs:
                ordinal = int(result_path.stem.rsplit("-", 1)[1])
                eval_path = storage / "eval" / f"eval-{ordinal:06d}.json"
                process_result_bundle_for_eval(
                    result_path,
                    eval_path,
                    lambda *_: True,
                    eval_config_id=CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=2,
                )
                pairs.append((result_path, eval_path))

            missing_output = storage / "missing.json"
            with self.assertRaisesRegex(EvalResultError, "missing"):
                create_eligible_template_manifest(
                    input_manifest, pairs[:-1], missing_output
                )
            self.assertFalse(missing_output.exists())

            duplicate_output = storage / "duplicate.json"
            with self.assertRaisesRegex(EvalResultError, "duplicate result"):
                create_eligible_template_manifest(
                    input_manifest, pairs + [pairs[0]], duplicate_output
                )
            self.assertFalse(duplicate_output.exists())

            for point in (
                "eligible_manifest_after_write",
                "eligible_manifest_after_fsync",
                "eligible_manifest_after_publish",
            ):
                with self.subTest(point=point):
                    output = storage / f"fault-{point}.json"
                    fault = OneShotFault(point)
                    with self.assertRaises(RuntimeError):
                        create_eligible_template_manifest(
                            input_manifest,
                            pairs,
                            output,
                            fault_injector=fault,
                        )
                    self.assertTrue(fault.triggered)
                    self.assertEqual(
                        output.exists(), point == "eligible_manifest_after_publish"
                    )
                    if output.exists():
                        EligibleTemplateManifest(output)


if __name__ == "__main__":
    unittest.main()
