import os
import time
import unittest
from concurrent.futures.process import BrokenProcessPool

from dexonomy.op.eval_data import _run_unordered


def square(x):
    return x * x


def die_on_seven(x):
    if x == 7:
        os._exit(3)  # like a MuJoCo fatal error that exits the worker process
    time.sleep(0.01)
    return x


def raise_on_seven(x):
    if x == 7:
        raise RuntimeError("bad sample")
    time.sleep(0.05)
    return x


EXIT_SCRIPT = """
import sys
from tests.test_eval_unordered_pool import raise_on_seven
from dexonomy.op.eval_data import _run_unordered
try:
    list(_run_unordered(raise_on_seven, range(400), 8))
except RuntimeError:
    sys.exit(7)
"""


class RunUnorderedTest(unittest.TestCase):
    def test_returns_every_result(self):
        self.assertEqual(sorted(_run_unordered(square, range(200), 4)), [x * x for x in range(200)])

    def test_dead_worker_fails_fast_instead_of_hanging(self):
        started = time.time()
        with self.assertRaises(BrokenProcessPool):
            list(_run_unordered(die_on_seven, range(100), 4))
        self.assertLess(time.time() - started, 30)


    def test_worker_exception_lets_the_process_exit(self):
        import subprocess
        import sys

        started = time.time()
        result = subprocess.run([sys.executable, "-c", EXIT_SCRIPT], timeout=60, env=dict(os.environ))
        self.assertEqual(result.returncode, 7)
        self.assertLess(time.time() - started, 60)


if __name__ == "__main__":
    unittest.main()
