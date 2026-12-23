import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.production import campaign_lane, campaign_watchdog


def make_campaign(root: Path, ordinals=(3, 1, 2)) -> dict:
    campaign = {
        "job_prefix": "t",
        "epoch_limit": 2,
        "n_cfg": 0,
        "hand": "sharpa_rl",
        "object_set": "objaverse_5k",
        "grasp_overrides": ["op.grasp.cdist=0"],
        "families": [{"ordinal": o, "dir": f"{o:02d}_F"} for o in ordinals],
        "lanes": [{"name": "a", "sbatch": ["--nodelist=x"]}, {"name": "b", "sbatch": ["--nodelist=y"]}],
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "campaign.json").write_text(json.dumps(campaign))
    return campaign


def complete_epoch(root: Path, family: str, epoch: int) -> None:
    path = root / "families" / family / "epochs" / f"epoch_{epoch:02d}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "checkpoint.json").write_text(json.dumps(
        {"status": "completed", "epoch": epoch, "counts": {"init": 10, "grasp": 5, "success": 4},
         "execution": {"host": "x.y", "stage_seconds": {"a": 60}}}))


class QueueTest(unittest.TestCase):
    def test_claims_follow_priority_and_skip_taken_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            families = make_campaign(root)["families"]
            with campaign_lane.Queue(root) as queue:
                first = queue.claim(families, "a", "100")
                second = queue.claim(families, "b", "200")
                self.assertEqual((first["ordinal"], second["ordinal"]), (3, 1))
                # A requeued job resumes its own claim before taking a new family.
                self.assertEqual(queue.claim(families, "a", "100")["ordinal"], 3)
                queue.finish(first, "done", {})
                queue.finish(second, "failed", {})
                self.assertEqual(queue.claim(families, "c", "300")["ordinal"], 2)
                self.assertIsNone(queue.claim(families, "d", "400"))


class LaneConstraintTest(unittest.TestCase):
    def test_restricted_family_goes_only_to_listed_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            families = make_campaign(root)["families"]
            families[0]["lanes"] = ["big"]
            with campaign_lane.Queue(root) as queue:
                self.assertEqual(queue.claim(families, "small", "1")["ordinal"], 1)
                self.assertEqual(queue.claim(families, "big", "2")["ordinal"], 3)

    def test_watchdog_does_not_submit_a_lane_with_nothing_claimable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = make_campaign(root, ordinals=(3,))
            campaign["families"][0]["lanes"] = ["b"]
            (root / "campaign.json").write_text(json.dumps(campaign))
            dog = WatchdogTest.watchdog(self, root, {})
            dog.tick()
            self.assertEqual(dog.submitted, ["b"])


class UsableGpusTest(unittest.TestCase):
    def run_with(self, smi_rows, env):
        out = "".join(f"{i}, {used}\n" for i, used in smi_rows)
        result = mock.Mock(stdout=out)
        with mock.patch.dict(campaign_lane.os.environ, env, clear=True), \
                mock.patch.object(campaign_lane.subprocess, "run", return_value=result):
            return campaign_lane.usable_gpus()

    def test_listing_of_the_allocated_gpus_only(self):
        rows = [(i, 4) for i in range(5)] + [(5, 22326), (6, 21856)]
        self.assertEqual(self.run_with(rows, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6"}), ([0, 1, 2, 3, 4], 7))

    def test_whole_node_listing_uses_slurm_global_ids(self):
        rows = [(i, 20000) for i in range(4)] + [(4, 4), (5, 22000), (6, 4), (7, 4)]
        env = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "SLURM_JOB_GPUS": "4,5,6,7"}
        self.assertEqual(self.run_with(rows, env), ([0, 2, 3], 4))

    def test_unmappable_listing_uses_every_visible_gpu(self):
        rows = [(i, 20000) for i in range(4)] + [(i, 4) for i in range(4, 8)]
        self.assertEqual(self.run_with(rows, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}), ([0, 1, 2, 3], 4))


class CircuitBreakerTest(unittest.TestCase):
    def test_two_quick_failures_disable_the_lane(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_campaign(root)
            with mock.patch.object(campaign_lane, "run_family", return_value=2), \
                    mock.patch.object(campaign_lane, "usable_gpus", return_value=([0], 1)), \
                    mock.patch.dict(campaign_lane.os.environ, {"SLURM_JOB_ID": "77"}):
                self.assertEqual(campaign_lane.main(["--campaign", str(root), "--lane", "a"]), 3)
            queue = root / "queue"
            self.assertEqual(sorted(p.stem for p in (queue / "failed").glob("*.json")), ["03"])
            self.assertEqual(list((queue / "claims").glob("*.json")), [])  # second family released
            self.assertTrue((queue / "disabled" / "a.json").exists())


class WatchdogTest(unittest.TestCase):
    def watchdog(self, root: Path, jobs: dict):
        args = argparse.Namespace(campaign=root, interval=0, stall_warn=3600, stall_requeue=10800,
                                  max_lane_submits=3, max_family_retries=1, once=True,
                                  progress_stall=3600, max_requeues=1)
        dog = campaign_watchdog.Watchdog(args)
        dog.squeue = lambda: jobs
        dog.submitted = []
        dog.submit = lambda lane: dog.submitted.append(lane["name"]) or f"9{len(dog.submitted)}"
        return dog

    def test_submits_missing_lanes_and_releases_stale_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            families = make_campaign(root)["families"]
            with campaign_lane.Queue(root) as queue:
                queue.claim(families, "a", "100")  # job 100 vanished
            dog = self.watchdog(root, {"500": {"name": "t_lane_b", "state": "RUNNING", "node": "y",
                                               "reason": "", "elapsed": "1:00"}})
            self.assertFalse(dog.tick())
            self.assertEqual(dog.submitted, ["a"])
            self.assertFalse(any((root / "queue" / "claims").iterdir()))
            events = (root / "watchdog" / "events.log").read_text()
            self.assertIn("RELEASE family 03", events)

    def test_retries_failed_families_then_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            families = make_campaign(root)["families"]
            dog = self.watchdog(root, {})
            for _ in range(2):
                with campaign_lane.Queue(root) as queue:
                    queue.finish(families[0], "failed", {})
                dog.tick()
            events = (root / "watchdog" / "events.log").read_text()
            self.assertIn("RETRY family 3", events)
            self.assertIn("ALERT family 3", events)

    def test_epoch_events_and_all_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            families = make_campaign(root)["families"]
            for family in families:
                for epoch in range(2):
                    complete_epoch(root, family["dir"], epoch)
                with campaign_lane.Queue(root) as queue:
                    queue.finish(family, "done", {})
            dog = self.watchdog(root, {})
            self.assertTrue(dog.tick())
            self.assertEqual(dog.submitted, [])
            status = json.loads((root / "watchdog" / "status.json").read_text())
            self.assertEqual((status["families_done"], status["epochs_done"]), (3, 6))
            self.assertEqual((root / "watchdog" / "events.log").read_text().count("EPOCH family"), 6)

    def test_frozen_progress_requeues_once_then_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_campaign(root)
            logs = root / "logs"
            logs.mkdir()
            (logs / "t_lane_a-700.out").write_text(
                "[x] epoch 0 eval progress: 1928/7333 (26.3%), 6.4/s, ETA 14 min\n")
            jobs = {"700": {"name": "t_lane_a", "state": "RUNNING", "node": "x", "reason": "", "elapsed": "1:00"}}
            with mock.patch.object(campaign_watchdog, "LOGS", logs), \
                    mock.patch.object(campaign_watchdog.subprocess, "run") as run:
                dog = self.watchdog(root, jobs)
                dog.tick()
                self.assertEqual(dog.state["progress"]["700"]["key"], "epoch 0 eval 1928/7333")
                dog.state["progress"]["700"]["since"] -= 3700
                dog.tick()
                run.assert_called_once()
                self.assertEqual(run.call_args[0][0], ["scontrol", "requeue", "700"])
                dog.state["progress"]["700"] = {"key": "epoch 0 eval 1928/7333", "since": 0}
                dog.tick()
                self.assertEqual(run.call_count, 1)  # requeue limit reached
            events = (root / "watchdog" / "events.log").read_text()
            self.assertIn("REQUEUE lane a job 700: progress 'epoch 0 eval 1928/7333' unchanged", events)
            self.assertIn("ALERT lane a job 700", events)

    def test_submit_passes_the_repository_and_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lane = make_campaign(root)["lanes"][0]
            args = argparse.Namespace(campaign=root)
            result = mock.Mock(returncode=0, stdout="42\n")
            with mock.patch.object(campaign_watchdog, "LOGS", root / "logs"), \
                    mock.patch.dict(campaign_watchdog.os.environ, {"SBATCH_PARTITION": "p"}, clear=True), \
                    mock.patch.object(campaign_watchdog.subprocess, "run", return_value=result) as run:
                self.assertEqual(campaign_watchdog.Watchdog(args).submit(lane), "42")
            self.assertEqual(run.call_args.kwargs["cwd"], campaign_watchdog.REPO)
            self.assertEqual(run.call_args.kwargs["env"], {
                "SBATCH_PARTITION": "p", "DEXONOMY_REPO_ROOT": str(campaign_watchdog.REPO),
                "DEXONOMY_ENV": sys.prefix})
            self.assertTrue((root / "logs").is_dir())

    def test_lane_command_passes_the_campaign_science(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = make_campaign(root)
            with mock.patch.object(campaign_lane.subprocess, "Popen") as popen:
                popen.return_value.wait.return_value = 0
                self.assertEqual(campaign_lane.run_family(campaign, campaign["families"][0], root / "f"), 0)
            command = popen.call_args[0][0]
            for expected in ("--hand", "sharpa_rl", "--object-set", "objaverse_5k", "--epoch-limit", "2",
                             "--grasp-override", "op.grasp.cdist=0", "--family", "3"):
                self.assertIn(expected, command)


if __name__ == "__main__":
    unittest.main()
