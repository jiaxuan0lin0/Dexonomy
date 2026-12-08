"""Crash-safe incremental completion logs for long dexrun stages.

``grasp_admm`` and ``eval`` record every finished input in ``path_log.txt``;
with ``skip_done=true`` a rerun skips those inputs.  Previously the log was
written only after the whole stage succeeded, so any interruption discarded
hours of finished work.  ``PathLogSpool`` appends finished paths to a private
spool and periodically publishes it with an atomic rename.  Only paths whose
outputs are already complete may be added, so a published log never names an
unfinished input.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import tempfile
import threading
import time
from pathlib import Path


class PathLogSpool:
    def __init__(
        self,
        log_path: str | os.PathLike,
        *,
        keep_existing: bool,
        checkpoint_seconds: float = 300.0,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            prefix=f".{self.log_path.name}.pending-", suffix=".txt", dir=self.log_path.parent
        )
        os.close(descriptor)
        self.spool_path = Path(name)
        self._stream = self.spool_path.open("w", encoding="utf-8", errors="surrogateescape")
        if keep_existing and self.log_path.is_file():
            with self.log_path.open("r", encoding="utf-8", errors="surrogateescape") as current:
                shutil.copyfileobj(current, self._stream, length=1024 * 1024)
        self.count = 0
        self._unpublished = 0
        self.checkpoint_seconds = float(checkpoint_seconds)
        self._last_checkpoint = time.monotonic()

    def add(self, path: str) -> None:
        self._stream.write(path)
        self._stream.write("\n")
        self.count += 1
        self._unpublished += 1
        if (
            self.checkpoint_seconds > 0
            and time.monotonic() - self._last_checkpoint >= self.checkpoint_seconds
        ):
            self.checkpoint()

    def checkpoint(self) -> None:
        """Atomically publish everything added so far without closing the spool."""
        self._last_checkpoint = time.monotonic()
        if not self._unpublished:
            return
        self._stream.flush()
        os.fsync(self._stream.fileno())
        descriptor, name = tempfile.mkstemp(
            prefix=f".{self.log_path.name}.checkpoint-", suffix=".txt", dir=self.log_path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as output, self.spool_path.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            os.replace(name, self.log_path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        self._unpublished = 0

    def commit(self) -> None:
        """Publish the complete log and drop the spool."""
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        if self.count:
            os.replace(self.spool_path, self.log_path)
        else:
            self.spool_path.unlink()

    def abort(self) -> None:
        """Keep the finished work of a failed or interrupted stage, then clean up."""
        try:
            if not self._stream.closed:
                self.checkpoint()
        finally:
            if not self._stream.closed:
                self._stream.close()
            if self.spool_path.exists():
                self.spool_path.unlink()


@contextlib.contextmanager
def sigterm_as_exit():
    """Turn SIGTERM into ``SystemExit`` so ``finally``/``except`` blocks run.

    Slurm cancellation and requeue send SIGTERM; Python's default action kills
    the process without unwinding, which would skip the final log checkpoint.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
