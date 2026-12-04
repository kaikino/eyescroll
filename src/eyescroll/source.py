"""Start the camera worker and read its records."""

from __future__ import annotations

import collections
import os
import subprocess
import sys
import threading
from typing import Callable

from . import features as ft
from .config import PERMISSION_HOLDER

EXIT_MESSAGES = {
    3: f"Camera access was denied. Allow it for {PERMISSION_HOLDER} in System Settings > "
    "Privacy & Security > Camera, then start eyescroll again.",
    4: "The camera could not be opened. Is another app holding it, or is the lid closed?",
    5: "The camera stopped delivering frames.",
    6: "The face model file is missing from the eyescroll package.",
}


def worker_command() -> list[str]:
    """How to start the camera worker. Inside Eyescroll.app there is no
    `python` to call: the app's own executable doubles as the worker."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--tracker"]
    return [sys.executable, "-m", "eyescroll.tracker"]


class TrackerSource:
    """Runs the camera worker (see worker_command) and calls back for every record.

    on_sample(t_capture, t_done, values_or_None) and on_info(width, height, fps)
    are called on a background reader thread; on_exit(code) once the worker ends.
    """

    def __init__(
        self,
        on_sample: Callable,
        on_info: Callable | None = None,
        on_exit: Callable | None = None,
        camera: str = "auto",
        width: int = 1920,
        height: int = 1080,
        preview: str | None = None,
    ):
        self.on_sample = on_sample
        self.on_info = on_info
        self.on_exit = on_exit
        self.camera = camera
        self.width = width
        self.height = height
        self.preview = preview
        self.proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stopping = False

    def start(self) -> None:
        r, w = os.pipe()
        cmd = worker_command() + [
            "--fd",
            str(w),
            "--camera",
            str(self.camera),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
        ]
        if self.preview:
            cmd += ["--preview", self.preview]
        self.proc = subprocess.Popen(
            cmd, pass_fds=(w,), stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        os.close(w)
        threading.Thread(target=self._log, args=(self.proc,), name="tracker-log", daemon=True).start()
        self._thread = threading.Thread(target=self._read, args=(r,), name="tracker-reader", daemon=True)
        self._thread.start()

    def _log(self, proc: subprocess.Popen) -> None:
        """Forward the worker's own messages; keep the inference libraries'
        start-up chatter back unless the worker dies unexpectedly."""
        verbose = bool(os.environ.get("EYESCROLL_DEBUG"))
        tail: collections.deque = collections.deque(maxlen=40)
        for line in proc.stderr:
            if verbose or line.startswith("[tracker]"):
                sys.stderr.write(line)
                sys.stderr.flush()
            else:
                tail.append(line)
        code = proc.wait()
        if code not in (0, 3, 4, 5, 6) and not self._stopping and not verbose:
            sys.stderr.write("".join(tail))
            sys.stderr.flush()

    def _read(self, fd: int) -> None:
        size = ft.RECORD_SIZE
        with os.fdopen(fd, "rb", buffering=0) as pipe:
            buf = b""
            while True:
                try:
                    chunk = pipe.read(size - len(buf))
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                if len(buf) < size:
                    continue
                try:
                    flags, t_cap, t_done, values = ft.unpack_record(buf)
                except ValueError:
                    break
                buf = b""
                if flags & ft.FLAG_INFO:
                    if self.on_info:
                        self.on_info(int(values[0]), int(values[1]), float(values[2]))
                    continue
                self.on_sample(t_cap, t_done, values if flags & ft.FLAG_FACE else None)
        code = self.proc.wait() if self.proc else 0
        if self.on_exit and not self._stopping:
            self.on_exit(code)

    def stop(self) -> None:
        self._stopping = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
