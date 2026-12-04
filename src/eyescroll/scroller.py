"""Gaze position -> scroll velocity -> scroll events.

ScrollController is pure logic (no macOS calls) so it can be tested and tuned
offline. ScrollEmitter turns its output into pixel-precise scroll-wheel events.

How it feels is decided here:

* The page is split into a top zone, a dead zone in the middle and a bottom
  zone. Speed is zero at the edge of the dead zone and rises smoothly the
  further out you look, so there is no jump when scrolling starts. While you
  read, this settles into the page gliding at your reading pace with your eyes
  resting just inside the zone.
* A glance has to stay in a zone briefly (dwell) before anything moves, so
  looking at the Dock or a tab bar does not kick the page.
* Velocity follows its target through a critically damped spring: it eases in,
  eases out, and never steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ScrollParams:
    dead_top: float = 0.30  # dead zone spans dead_top..dead_bottom of the page
    dead_bottom: float = 0.70
    full_at: float = 0.04  # full speed is reached this far inside the page edge
    max_speed: float = 1300.0  # points per second at full deflection
    curve: float = 2.0  # speed = max * depth**curve
    dwell: float = 0.22  # seconds in a zone before scrolling starts
    grace: float = 0.25  # seconds out of a zone before the dwell must be repeated
    off_margin: float = 0.30  # this far past the page edge = not looking at the page
    side_margin: float = 0.30  # same, horizontally
    rise: float = 0.40  # seconds to reach ~90% of a higher target speed
    fall: float = 0.20  # seconds to shed ~90% of speed when stopping
    reverse: bool = False  # flip direction


SPEEDS = {"Slow": 700.0, "Medium": 1300.0, "Fast": 2200.0}
DEAD_ZONES = {"Small": (0.36, 0.64), "Medium": (0.30, 0.70), "Large": (0.24, 0.76)}


class ScrollController:
    """Call update() once per display frame; it returns whole points to scroll."""

    def __init__(self, params: ScrollParams | None = None):
        self.p = params or ScrollParams()
        self.v = 0.0  # current velocity, points/s, + = page content moves up (scroll down)
        self.a = 0.0
        self.acc = 0.0  # sub-point remainder
        self.zone = 0  # -1 top, 0 none, +1 bottom
        self.zone_since = 0.0
        self.left_at = None
        self.target = 0.0
        self.depth = 0.0

    def reset(self) -> None:
        self.v = self.a = self.acc = 0.0
        self.zone = 0
        self.left_at = None
        self.target = 0.0
        self.depth = 0.0

    def _zone_depth(self, x: float, y: float) -> tuple[int, float]:
        """Which zone (x, y) is in and how deep, with y in page units (0 top, 1 bottom)."""
        p = self.p
        if x < -p.side_margin or x > 1.0 + p.side_margin:
            return 0, 0.0
        if y < -p.off_margin or y > 1.0 + p.off_margin:
            return 0, 0.0
        if y > p.dead_bottom:
            span = max(1.0 - p.full_at - p.dead_bottom, 1e-3)
            return 1, min((y - p.dead_bottom) / span, 1.0)
        if y < p.dead_top:
            span = max(p.dead_top - p.full_at, 1e-3)
            return -1, min((p.dead_top - y) / span, 1.0)
        return 0, 0.0

    def update(self, t: float, dt: float, gaze_xy: tuple[float, float] | None, active: bool = True) -> int:
        """Advance to time t.

        gaze_xy: gaze in page units, or None when there is no trustworthy gaze.
        active:  False pauses (the page glides to a stop).
        Returns the number of points to scroll this frame: + = scroll down.
        """
        p = self.p
        zone, depth = (0, 0.0)
        if gaze_xy is not None and active:
            zone, depth = self._zone_depth(*gaze_xy)

        if zone != 0:
            if zone != self.zone:
                self.zone, self.zone_since = zone, t
            self.left_at = None
        elif self.zone != 0:
            # Briefly leaving (noise at the zone edge, a blink) keeps the dwell credit.
            if self.left_at is None:
                self.left_at = t
            if t - self.left_at > p.grace or not active:
                self.zone, self.left_at = 0, None

        target = 0.0
        if zone != 0 and t - self.zone_since >= p.dwell:
            target = zone * p.max_speed * depth**p.curve
            if p.reverse:
                target = -target
        self.target, self.depth = target, depth * zone

        # Critically damped spring on velocity, integrated exactly so it stays
        # stable whatever the frame time. Slowing down uses a stiffer spring.
        speeding_up = abs(target) > abs(self.v) and target * self.v >= 0.0
        omega = 3.9 / max(p.rise if speeding_up else p.fall, 1e-3)
        dt = min(max(dt, 0.0), 0.1)
        before = self.v
        e = self.v - target
        k = self.a + omega * e
        decay = math.exp(-omega * dt)
        self.v = target + (e + k * dt) * decay
        self.a = (self.a - omega * k * dt) * decay
        # Stopping must never tip over into a nudge the other way.
        if target == 0.0 and (abs(self.v) < 1.0 or self.v * before < 0.0):
            self.v = self.a = 0.0
            self.acc = 0.0

        self.acc += self.v * dt
        whole = int(self.acc)  # truncates toward zero
        self.acc -= whole
        return whole


class ScrollEmitter:
    """Posts continuous (pixel-precise) scroll-wheel events, like a trackpad does."""

    def __init__(self, pid: int | None = None):
        import Quartz

        self.q = Quartz
        self.pid = pid  # post to one process only (used by the self-test)
        self.source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)

    def can_post(self) -> bool:
        return bool(self.q.CGPreflightPostEventAccess())

    def scroll(self, points: int) -> None:
        """Scroll down by `points` (negative = up)."""
        if points == 0:
            return
        q = self.q
        delta = -int(points)  # wheel deltas are positive for "content moves down"
        ev = q.CGEventCreateScrollWheelEvent(self.source, q.kCGScrollEventUnitPixel, 1, delta)
        if ev is None:
            return
        q.CGEventSetIntegerValueField(ev, q.kCGScrollWheelEventIsContinuous, 1)
        if self.pid is not None:
            q.CGEventPostToPid(self.pid, ev)
        else:
            q.CGEventPost(q.kCGSessionEventTap, ev)
