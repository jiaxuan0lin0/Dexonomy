import os
import signal
import tempfile
import unittest
from pathlib import Path

from dexonomy.util.path_log import PathLogSpool, sigterm_as_exit


class PathLogSpoolTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.log = Path(self.temporary.name) / "log" / "path_log.txt"

    def tearDown(self):
        self.temporary.cleanup()

    def spools(self):
        return sorted(p.name for p in self.log.parent.iterdir() if p.name != self.log.name)

    def test_checkpoint_publishes_without_closing(self):
        spool = PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=0)
        spool.add("/a.npy")
        self.assertFalse(self.log.exists())
        spool.checkpoint()
        self.assertEqual(self.log.read_text(), "/a.npy\n")
        spool.add("/b.npy")
        spool.commit()
        self.assertEqual(self.log.read_text(), "/a.npy\n/b.npy\n")
        self.assertEqual(self.spools(), [])

    def test_periodic_checkpoint(self):
        spool = PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=1e-9)
        spool.add("/a.npy")
        self.assertEqual(self.log.read_text(), "/a.npy\n")
        spool.commit()

    def test_resume_keeps_existing_entries(self):
        self.log.parent.mkdir(parents=True)
        self.log.write_text("/old.npy\n")
        spool = PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=0)
        spool.add("/new.npy")
        spool.commit()
        self.assertEqual(self.log.read_text(), "/old.npy\n/new.npy\n")

    def test_without_skip_done_the_log_is_replaced(self):
        self.log.parent.mkdir(parents=True)
        self.log.write_text("/old.npy\n")
        spool = PathLogSpool(self.log, keep_existing=False, checkpoint_seconds=0)
        spool.add("/new.npy")
        spool.commit()
        self.assertEqual(self.log.read_text(), "/new.npy\n")

    def test_commit_without_new_work_leaves_log_untouched(self):
        self.log.parent.mkdir(parents=True)
        self.log.write_text("/old.npy\n")
        PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=0).commit()
        self.assertEqual(self.log.read_text(), "/old.npy\n")
        self.assertEqual(self.spools(), [])

    def test_abort_keeps_finished_work(self):
        spool = PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=0)
        spool.add("/a.npy")
        spool.abort()
        self.assertEqual(self.log.read_text(), "/a.npy\n")
        self.assertEqual(self.spools(), [])

    def test_abort_without_work_creates_no_log(self):
        PathLogSpool(self.log, keep_existing=True, checkpoint_seconds=0).abort()
        self.assertFalse(self.log.exists())
        self.assertEqual(self.spools(), [])

    def test_sigterm_becomes_system_exit(self):
        before = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(SystemExit) as raised:
            with sigterm_as_exit():
                os.kill(os.getpid(), signal.SIGTERM)
                for _ in range(1000):  # the handler runs between bytecodes
                    pass
        self.assertEqual(raised.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)


if __name__ == "__main__":
    unittest.main()
