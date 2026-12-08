import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools.production import run_epoch_pipeline as pipeline


class EpochLimitFiveTest(unittest.TestCase):
    def test_five_epoch_limit_preserves_ten_epoch_identity_and_avoids_final_marker(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "family"
            template_dir = Path(raw) / "templates"
            for epoch in range(5):
                checkpoint = root / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "epoch": epoch,
                            "published_catalog_id": f"catalog-{epoch}",
                            "published_catalog_sha256": f"sha-{epoch}",
                        }
                    ),
                    encoding="utf-8",
                )
            args = argparse.Namespace(
                dexrun="/dexrun",
                epoch_limit=5,
                stage_mode="barrier_all_gpus",
                init_gpus=(0,),
                grasp_gpus=(0,),
                n_cfg=0,
            )

            def catalog(_path, *, expected_epoch):
                return {
                    "catalog_id": f"catalog-{expected_epoch}",
                    "sha256": f"sha-{expected_epoch}",
                }

            with mock.patch.object(pipeline, "parse_args", return_value=args), mock.patch.object(
                pipeline, "_resolve_executable", return_value="/dexrun"
            ), mock.patch.object(
                pipeline,
                "_prepare_run",
                return_value=(Path(raw), root, template_dir, {}, []),
            ), mock.patch.object(
                pipeline, "_validate_catalog", side_effect=catalog
            ), mock.patch.object(pipeline, "_assert_template_guard"):
                self.assertEqual(pipeline.main([]), 0)

            self.assertEqual(pipeline.TOTAL_EPOCHS, 10)
            self.assertFalse((root / "checkpoint.json").exists())


if __name__ == "__main__":
    unittest.main()
