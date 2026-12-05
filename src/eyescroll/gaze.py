"""Raw per-frame features -> a steady gaze estimate.

Three things stand between a per-frame regression output and something you can
drive scrolling with:

* blinks: a closing eyelid looks exactly like looking down. Frames around a
  blink are discarded, including the couple of half-closed frames *before* the
  blink is recognisable - which is why the pipeline runs two frames behind.
  What separates a blink from really looking at the bottom edge (where the
  lids also sit low) is time: a blink is over in a third of a second. Lids
  that stay low are a posture, and are believed again. Shut eyes never are.
* a face that is not all there: when the face leaves the camera picture, or is
  partly cut off by its edge, there is nothing to go on - a cut-off face still
  yields landmarks, but measured on real frames the estimate then swings by a
  quarter to half of the screen. Scrolling must stop at once: a dropped frame
  or two are bridged with the last estimate, but a gap that fills the
  lookahead is a face that has gone (a blink gets a far longer benefit of the
  doubt). The frames just before it went are not acted on either, and after a
  real absence the face has to be back for a moment before it is believed.
* single-frame glitches: a 3-frame median removes them.
* jitter: a One Euro filter smooths hard when the eyes are still and lets go
  when they move, so a real glance to the bottom of the page is not delayed.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import features as ft
from .model import GazeModel

OK, BLINK, NO_FACE, EDGE, NO_MODEL = "ok", "blink", "no-face", "edge", "no-model"  # EDGE: face partly out of the picture


class OneEuro:
    """One Euro filter (Casiez et al. 2012) for irregularly sampled data."""

    def __init__(self, min_cutoff: float = 0.7, beta: float = 0.5, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx += a_d * ((x - self.x) / dt - self.dx)
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x += a * (x - self.x)
        self.t = t
        return self.x


@dataclass
class Gaze:
    t: float  # capture time of the frame this estimate describes
    x: float
    y: float
    valid: bool  # False: do not act on x/y
    state: str = OK
    raw_y: float = 0.0


@dataclass
class GazeParams:
    lookahead: int = 2  # frames the output runs behind, to veto pre-blink frames
    blink_pad: float = 0.13  # seconds ignored after the last closed-eye frame
    hold: float = 0.60  # how long a blink/dropout may reuse the last estimate
    max_blink: float = 0.35  # half-closed for longer than this is not a blink
    settle: float = 0.5  # a face that was gone for this long must be back for as long before it counts
    # Enough of the face in the picture: with less than about 85% of the mesh
    # inside, or the eyes nearly at the edge, the estimate stops being usable.
    # Coming back takes a little more, so sitting right at the limit does not flicker.
    frame_min: float = 0.85
    frame_back: float = 0.90
    room_min: float = 0.25
    room_back: float = 0.35
    min_cutoff: float = 0.7
    beta: float = 0.5


class GazePipeline:
    def __init__(self, model: GazeModel | None, params: GazeParams | None = None):
        self.p = params or GazeParams()
        self.model = model
        self.fx = OneEuro(self.p.min_cutoff, self.p.beta)
        self.fy = OneEuro(self.p.min_cutoff, self.p.beta)
        self.buf: deque = deque(maxlen=self.p.lookahead + 2)
        self.last: Gaze | None = None
        self.last_good_t = -1e9
        self.blink_until = -1e9
        self.low_since = None  # start of the current run of half-closed frames
        self.cut_off = False  # the face is partly outside the camera picture
        self.away = ""  # NO_FACE or EDGE once the face has been gone too long to bridge
        self.away_t = 0.0  # when that was
        self.seen_since = None  # start of the current run of frames with a whole face

    def set_model(self, model: GazeModel | None) -> None:
        self.model = model
        self.reset()

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()
        self.buf.clear()
        self.last = None
        self.last_good_t = -1e9
        self.blink_until = -1e9
        self.low_since = None
        self.cut_off = False
        self.away = ""
        self.seen_since = None

    def framed(self, values: np.ndarray) -> bool:
        """Is enough of the face inside the camera picture to trust the eyes?"""
        i = ft.N_FEATURES + ft.A["eye_room"]
        if len(values) <= i:
            return True  # a recording from before this was measured
        p = self.p
        in_frame, room = values[ft.N_FEATURES + ft.A["in_frame"]], values[i]
        if self.cut_off:
            self.cut_off = bool(in_frame < p.frame_back or room < p.room_back)
        else:
            self.cut_off = bool(in_frame < p.frame_min or room < p.room_min)
        return not self.cut_off

    def lids(self, values: np.ndarray) -> int:
        """0 open, 1 half-closed (a blink, or looking very low), 2 shut."""
        m = self.model
        aperture = values[ft.N_FEATURES + ft.A["aperture"]]
        if aperture < m.aperture_closed:
            return 2
        if aperture < m.aperture_min or values[ft.N_FEATURES + ft.A["blink"]] > m.blink_thr:
            return 1
        return 0

    def _is_blink(self, t: float, values: np.ndarray) -> bool:
        lids = self.lids(values)
        if lids != 1:
            self.low_since = None
            return lids == 2
        if self.low_since is None:
            self.low_since = t
        return t - self.low_since <= self.p.max_blink

    def push(self, t: float, values: np.ndarray | None) -> Gaze:
        """Feed one camera frame; get the current best estimate back."""
        if self.model is None:
            return Gaze(t, 0.5, 0.5, False, NO_MODEL)

        gone = NO_FACE if values is None else ("" if self.framed(values) else EDGE)
        if gone:
            self.seen_since = None
            entry = (t, None, False, gone)
        else:
            if self.seen_since is None:
                self.seen_since = t
            blink = self._is_blink(t, values)
            entry = (t, None if blink else self.model.predict(values), blink, "")
        self.buf.append(entry)

        la = self.p.lookahead
        if len(self.buf) < la + 1:
            return self._hold(t, BLINK)
        # The frame being reported sits `la` frames back; everything newer is lookahead.
        items = list(self.buf)
        c = len(items) - 1 - la
        tc, pred, _, _ = items[c]
        gone = [why for _, _, _, why in items[c:] if why]
        if gone:
            # Not there, or on its way out: the frames just before a face
            # leaves the picture are the worst ones, so they are not used. A
            # gap shorter than the lookahead is bridged with the last estimate;
            # one that fills it is a face that has gone.
            if self.away:
                self.away = gone[-1]  # cut off first, then gone altogether: say what it is now
            elif len(gone) > la:
                self.away, self.away_t = gone[0], tc
            return self._hold(tc, gone[0])
        window = items[max(c - 1, 0) :]
        blink_times = [bt for bt, _, b, _ in window if b]
        if blink_times:
            # Lids reopen more slowly than they close, so pad the far side.
            self.blink_until = max(self.blink_until, max(blink_times) + self.p.blink_pad)
            return self._hold(tc, BLINK)
        if pred is None:
            return self._hold(tc, NO_FACE)
        if tc < self.blink_until:
            return self._hold(tc, BLINK)

        if self.away:
            # Back in view. After a real absence, sitting down again is not
            # reading yet: wait a moment. A hiccup of the tracker is let off.
            absent = self.seen_since - self.away_t
            if absent > self.p.settle and tc - self.seen_since < self.p.settle:
                return self._hold(tc, self.away)
            self.away = ""
            self.fx.reset()
            self.fy.reset()

        near = [q for _, q, _, _ in items[max(c - 1, 0) : c + 2] if q is not None]
        med = np.median(np.stack(near), axis=0)
        if tc - self.last_good_t > self.p.hold:
            self.fx.reset()  # stale state: start again from this sample
            self.fy.reset()
        x = self.fx(tc, float(med[0]))
        y = self.fy(tc, float(med[1]))
        self.last_good_t = tc
        self.last = Gaze(tc, x, y, True, OK, float(med[1]))
        return self.last

    def _hold(self, t: float, state: str) -> Gaze:
        """During a blink or dropout, keep the last estimate for a short while."""
        if self.last is None:
            return Gaze(t, 0.5, 0.5, False, self.away or state)
        if self.away:  # the face has been gone: nothing old is worth holding on to
            return Gaze(t, self.last.x, self.last.y, False, self.away, self.last.raw_y)
        valid = t - self.last_good_t <= self.p.hold
        return Gaze(t, self.last.x, self.last.y, valid, state, self.last.raw_y)
