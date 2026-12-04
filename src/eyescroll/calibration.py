"""The calibration routine, as a clock-driven state machine with no UI in it.

A dot visits 25 spots. The first four are a warm-up and are thrown away: in
the opening seconds people stare wide-eyed and are still finding the rhythm,
and eye openness is exactly what the model reads vertical gaze from. The other
21 (7 rows x 3 columns - rows matter most here) are used. Their order hops
around the screen so that slow posture drift cannot masquerade as gaze, but
never leaps so far that the dot gets lost.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import features as ft
from .model import CalibrationError, GazeModel, clean_fixation, fit

INTRO, POINTS, RESULT, FAILED = "intro", "points", "result", "failed"

# (row, column) visiting order. Chosen so that row and column are uncorrelated
# with time, the same row never comes twice running, and no step is a long
# diagonal.
ORDER = [
    (3, 0), (2, 1), (0, 1), (4, 2), (6, 1), (5, 1), (4, 0),
    (3, 1), (1, 0), (3, 2), (1, 1), (5, 2), (1, 2), (0, 2),
    (4, 1), (6, 2), (2, 2), (0, 0), (2, 0), (5, 0), (6, 0),
]  # fmt: skip
COLS = (0.08, 0.5, 0.92)
WARMUP = [(0.5, 0.5), (0.25, 0.3), (0.7, 0.75), (0.4, 0.6)]
MIN_FRAMES = 6


@dataclass
class Timing:
    lead: float = 1.2  # the first dot just sits there: time to find it
    move: float = 0.50  # dot glides to the next spot
    settle: float = 0.45  # eyes land and steady (also absorbs camera latency)
    collect: float = 0.60  # frames used

    @property
    def per_point(self) -> float:
        return self.move + self.settle + self.collect


def grid(top: float = 0.05, bottom: float = 0.97) -> list[tuple[float, float]]:
    rows = (top, 0.20, 0.35, 0.50, 0.65, 0.80, bottom)
    return [(COLS[c], rows[r]) for r, c in ORDER]


def _ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class CalibrationSession:
    """Feed it clock time and camera frames; ask it what to draw."""

    def __init__(self, top: float = 0.05, timing: Timing | None = None):
        self.timing = timing or Timing()
        self.targets = grid(top=top)  # the ones that count
        self.path = WARMUP + self.targets  # everything the dot visits
        self.phase = INTRO
        self.t0 = 0.0  # start of the current phase
        self.model: GazeModel | None = None
        self.error = ""
        self.raw = None
        self._lock = threading.Lock()
        self._frames: list[tuple[float, np.ndarray]] = []
        self.last_face_t = -1e9

    @property
    def duration(self) -> float:
        return self.timing.lead + self.timing.per_point * len(self.path)

    # --- input ---------------------------------------------------------------
    def add_sample(self, t_capture: float, values: np.ndarray | None) -> None:
        """Called for every camera frame (any thread)."""
        if values is None:
            return
        self.last_face_t = t_capture
        if self.phase == POINTS:
            with self._lock:
                self._frames.append((t_capture, np.array(values, dtype=np.float32)))

    def begin(self, t: float) -> None:
        with self._lock:
            self._frames.clear()
        self.model, self.error, self.raw = None, "", None
        self.phase, self.t0 = POINTS, t

    def tick(self, t: float) -> None:
        """Advance phases. Fitting happens here when recording ends."""
        if self.phase == POINTS and t - self.t0 >= self.duration:
            self._finish(t)

    # --- what to show ----------------------------------------------------------
    def face_visible(self, t: float) -> bool:
        return t - self.last_face_t < 0.5

    def progress(self, t: float) -> float:
        if self.phase == POINTS:
            return min(max((t - self.t0) / self.duration, 0.0), 1.0)
        return 0.0 if self.phase == INTRO else 1.0

    def dot(self, t: float) -> tuple[float, float, float] | None:
        """(x, y, ring) of the dot. ring runs 1 -> 0 while frames are being
        collected and is 1 otherwise; None when no dot should be shown."""
        if self.phase != POINTS:
            return None
        tm = self.timing
        e = t - self.t0 - tm.lead
        if e < 0:
            return (*self.path[0], 1.0)
        i = min(int(e / tm.per_point), len(self.path) - 1)
        u = e - i * tm.per_point
        x1, y1 = self.path[i]
        x0, y0 = self.path[i - 1] if i > 0 else self.path[0]
        k = _ease(u / tm.move)
        ring = 1.0 - min(max((u - tm.move - tm.settle) / tm.collect, 0.0), 1.0)
        return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, ring

    # --- fitting -------------------------------------------------------------
    def labelled(self):
        """Split the recording into (frames, targets, groups, raw log)."""
        tm = self.timing
        with self._lock:
            frames = list(self._frames)
        width = ft.N_FEATURES + ft.N_AUX
        if not frames:
            return np.zeros((0, width)), np.zeros((0, 2)), np.zeros(0, int), None
        t = np.array([f[0] for f in frames])
        v = np.stack([f[1] for f in frames])
        label = np.full(len(t), -2)  # -2: not used (travel, warm-up, blinks)
        xs, ys, gs = [], [], []
        for i, (tx, ty) in enumerate(self.targets):
            start = self.t0 + tm.lead + (len(WARMUP) + i) * tm.per_point + tm.move + tm.settle
            idx = np.nonzero((t >= start) & (t < start + tm.collect))[0]
            if len(idx) < MIN_FRAMES:
                continue
            good = idx[clean_fixation(v[idx])]
            if len(good) < MIN_FRAMES:
                continue
            label[good] = i
            xs.append(v[good])
            ys.append(np.tile((tx, ty), (len(good), 1)))
            gs.append(np.full(len(good), i))
        raw = {"t": t, "values": v, "label": label, "targets": np.array(self.targets), "version": 2}
        if not xs:
            return np.zeros((0, width)), np.zeros((0, 2)), np.zeros(0, int), raw
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), raw

    def _finish(self, t: float) -> None:
        x, y, g, self.raw = self.labelled()
        try:
            if len(x) == 0:
                raise CalibrationError("No usable frames - the camera could not see your eyes.")
            self.model = fit(x, y, g)
            self.phase = RESULT
        except CalibrationError as exc:
            self.error = str(exc)
            self.phase = FAILED
        except np.linalg.LinAlgError:
            self.error = "The recording was too uniform to fit. Please try again."
            self.phase = FAILED
        self.t0 = t
