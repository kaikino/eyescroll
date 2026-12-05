"""A synthetic 'user' for tests: gaze + head pose -> plausible feature frames."""

import numpy as np

from eyescroll import features as ft


class FakeFace:
    """Linear-ish eye model with realistic noise and cross-talk from head pose."""

    def __init__(self, seed=0, noise=1.0):
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def frame(self, gx, gy, head=(0.0, 0.0, 0.0), blink=False):
        """gx, gy: where on the screen the eyes point (0..1). head: (pitch, yaw, lean)."""
        r = self.rng
        n = self.noise
        pitch, yaw, lean = head
        # Turning the head down while fixating makes the eyes roll up in the head.
        ey = (gy - 0.5) - 2.2 * pitch
        ex = (gx - 0.5) - 1.8 * yaw
        v = np.zeros(ft.N_FEATURES + ft.N_AUX, dtype=np.float32)
        v[ft.F["iris_y"]] = -0.016 + 0.020 * ey + 0.03 * pitch + r.normal(0, 0.0016 * n)
        v[ft.F["iris_x"]] = 0.003 + 0.050 * ex + r.normal(0, 0.0025 * n)
        v[ft.F["lid_up"]] = -0.045 + 0.030 * ey + r.normal(0, 0.0035 * n)
        v[ft.F["lid_lo"]] = 0.019 + 0.006 * ey + r.normal(0, 0.0014 * n)
        v[ft.F["bs_down"]] = np.clip(0.45 + 0.6 * ey + r.normal(0, 0.03 * n), 0, 1)
        v[ft.F["bs_up"]] = np.clip(0.05 - 0.15 * ey + r.normal(0, 0.004 * n), 0, 1)
        v[ft.F["bs_horiz"]] = 0.9 * ex + r.normal(0, 0.04 * n)
        v[ft.F["bs_squint"]] = 0.25 + r.normal(0, 0.03 * n)
        v[ft.F["pitch"]] = -0.27 - pitch + r.normal(0, 0.002 * n)  # nodding down reads more negative
        v[ft.F["yaw"]] = yaw + r.normal(0, 0.0012 * n)
        v[ft.F["roll"]] = -0.03 + r.normal(0, 0.002 * n)
        v[ft.F["face_x"]] = -0.02 + 0.3 * yaw + r.normal(0, 0.001 * n)
        v[ft.F["face_y"]] = 0.02 + 0.3 * pitch + r.normal(0, 0.002 * n)
        v[ft.F["face_scale"]] = 0.143 * (1 + lean) + r.normal(0, 0.0009 * n)
        aperture = v[ft.F["lid_lo"]] - v[ft.F["lid_up"]]
        blink_score = np.clip(0.25 + 0.35 * ey + r.normal(0, 0.04 * n), 0, 1)
        if blink:
            aperture, blink_score = 0.008, 0.8
            v[ft.F["lid_up"]] = v[ft.F["lid_lo"]] - aperture
            v[ft.F["iris_y"]] += 0.02
            v[ft.F["bs_down"]] = 0.9
        v[ft.N_FEATURES + ft.A["blink"]] = blink_score
        v[ft.N_FEATURES + ft.A["aperture"]] = aperture
        v[ft.N_FEATURES + ft.A["face_px"]] = 275
        v[ft.N_FEATURES + ft.A["in_frame"]] = 1.0  # the whole face in the picture, eyes well inside
        v[ft.N_FEATURES + ft.A["eye_room"]] = 1.5
        return v


def calibration_set(face, targets, frames=18, wobble=0.03):
    """Frames for a set of fixations. `wobble` is how repeatably the eyes sit
    for the same target, in screen heights - the dominant error in real data."""
    xs, ys, gs = [], [], []
    drift = 0.0
    for g, (tx, ty) in enumerate(targets):
        drift += face.rng.normal(0, 0.002)  # slow posture drift
        ox, oy = face.rng.normal(0, wobble, 2)
        for _ in range(frames):
            xs.append(face.frame(tx + ox, ty + oy, head=(drift, 0.3 * drift, 0.0)))
            ys.append((tx, ty))
            gs.append(g)
    return np.stack(xs), np.array(ys), np.array(gs)


GRID = [(x, y) for y in (0.05, 0.20, 0.35, 0.5, 0.65, 0.80, 0.97) for x in (0.08, 0.5, 0.92)]
