"""Per-user gaze model: feature vector -> where on the screen you are looking.

A small ridge regression fitted to the calibration recording. It is linear and
uses only the eye features, both on purpose:

* A linear map extrapolates sensibly past the screen edges, so "below the
  screen" reads as below rather than as garbage.
* A calibration is ~20 fixations, and what limits accuracy is how repeatably
  the eyes sit for the same target (about 10% of the screen height), not frame
  noise. With that little, that noisy data, every extra weight costs accuracy.
  Head-pose weights in particular cannot be learned from a calibration in
  which the head barely moves - fitting them anyway made the estimate swing
  wildly as soon as the head did move.

Head pitch is handled with one fixed, physically motivated term instead: nod
down while looking at the same spot and the eyes roll up in the head by the
same angle, which the eye features alone would read as looking higher.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import features as ft

Y_FEATURES = ("iris_y", "lid_up", "lid_lo", "bs_down", "bs_up")
X_FEATURES = ("iris_x", "bs_horiz")
_COLS = ([ft.F[n] for n in X_FEATURES], [ft.F[n] for n in Y_FEATURES])

# Screen heights of gaze shift per radian of head pitch. Geometry says about
# 2.8 for a laptop at arm's length; the measured effect is smaller, because
# MediaPipe's pitch only partly follows a real nod. 1.5 removes the bias seen
# in recordings without amplifying pose noise.
PITCH_GAIN = 1.5

LAMBDAS = np.logspace(-3.0, 1.0, 17)
MIN_TARGETS = 8
VERSION = 2


class CalibrationError(Exception):
    pass


@dataclass
class GazeModel:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray  # (2, F): row 0 -> x, row 1 -> y; zero for unused features
    b: np.ndarray  # (2,)
    pitch_ref: float = 0.0
    pitch_gain: float = PITCH_GAIN
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    blink_thr: float = 0.6  # eyeBlink score above this = lids half-closed
    aperture_min: float = 0.02  # lid opening below this = lids half-closed
    aperture_closed: float = 0.01  # lid opening below this = eyes shut
    cv_rmse: tuple[float, float] = (0.0, 0.0)
    lam: tuple[float, float] = (1.0, 1.0)
    created: float = 0.0
    n_targets: int = 0
    n_dropped: int = 0
    feature_names: tuple[str, ...] = ft.FEATURES

    def predict_raw(self, feats: np.ndarray) -> np.ndarray:
        f = np.asarray(feats[: len(self.mean)], dtype=np.float64)
        out = self.w @ ((f - self.mean) / self.std) + self.b
        out[1] -= self.pitch_gain * (f[ft.F["pitch"]] - self.pitch_ref)
        return out

    def predict(self, feats: np.ndarray) -> np.ndarray:
        """Normalised screen position (x right, y down; 0..1 is on screen)."""
        return self.predict_raw(feats) + self.offset

    def quality(self) -> str:
        e = self.cv_rmse[1]
        if e < 0.07:
            return "Excellent"
        if e < 0.11:
            return "Good"
        if e < 0.16:
            return "Fair"
        return "Poor"

    def to_json(self) -> dict:
        return {
            "version": VERSION,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "w": self.w.tolist(),
            "b": self.b.tolist(),
            "pitch_ref": self.pitch_ref,
            "pitch_gain": self.pitch_gain,
            "offset": self.offset.tolist(),
            "blink_thr": self.blink_thr,
            "aperture_min": self.aperture_min,
            "aperture_closed": self.aperture_closed,
            "cv_rmse": list(self.cv_rmse),
            "lam": list(self.lam),
            "created": self.created,
            "n_targets": self.n_targets,
            "n_dropped": self.n_dropped,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "GazeModel | None":
        """The saved model, or None if there is none or it is from an older version."""
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if d.get("version") != VERSION or tuple(d.get("feature_names", ())) != ft.FEATURES:
            return None
        return cls(
            mean=np.array(d["mean"]),
            std=np.array(d["std"]),
            w=np.array(d["w"]),
            b=np.array(d["b"]),
            pitch_ref=float(d["pitch_ref"]),
            pitch_gain=float(d["pitch_gain"]),
            offset=np.array(d.get("offset", [0.0, 0.0])),
            blink_thr=float(d["blink_thr"]),
            aperture_min=float(d["aperture_min"]),
            aperture_closed=float(d["aperture_closed"]),
            cv_rmse=tuple(d["cv_rmse"]),
            lam=tuple(d["lam"]),
            created=float(d.get("created", 0.0)),
            n_targets=int(d.get("n_targets", 0)),
            n_dropped=int(d.get("n_dropped", 0)),
        )


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x)))) * 1.4826


def clean_fixation(frames: np.ndarray) -> np.ndarray:
    """Boolean mask of the frames of one fixation that are usable.

    Drops blinks (judged against this fixation's own typical lid opening, since
    "half closed" is normal when looking at the bottom of the screen) and frames
    where the eyes wandered off the target.
    """
    blink = frames[:, ft.N_FEATURES + ft.A["blink"]]
    aperture = frames[:, ft.N_FEATURES + ft.A["aperture"]]
    keep = (blink < np.median(blink) + 0.2) & (aperture > 0.7 * np.median(aperture))
    if keep.sum() >= 4:
        # Robust distance over the eye features together: a glance away moves
        # iris and lid at once, which is easier to spot jointly than one by one.
        d2 = np.zeros(len(frames))
        worst = np.zeros(len(frames))
        for name in ("iris_y", "iris_x", "lid_up"):
            col = frames[:, ft.F[name]]
            zed = np.abs(col - np.median(col[keep])) / max(_mad(col[keep]), 1e-4)
            d2 += zed**2
            worst = np.maximum(worst, zed)
        keep &= (d2 < 12.0) & (worst < 3.2)
    return keep


def _ridge(z: np.ndarray, y: np.ndarray, lam: float):
    """Ridge with an unpenalised intercept. Returns (coef, intercept)."""
    zm, ym = z.mean(axis=0), float(y.mean())
    zc = z - zm
    coef = np.linalg.solve(zc.T @ zc + lam * len(z) * np.eye(z.shape[1]), zc.T @ (y - ym))
    return coef, ym - float(zm @ coef)


def _held_out(z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Error on each target when the model is fitted to all the others."""
    err = np.empty(len(z))
    idx = np.arange(len(z))
    for i in idx:
        coef, icpt = _ridge(z[idx != i], y[idx != i], lam)
        err[i] = z[i] @ coef + icpt - y[i]
    return err


def _choose(z: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(lambda, held-out errors): the most regularised lambda within 5% of the best."""
    errs = [_held_out(z, y, lam) for lam in LAMBDAS]
    rmse = np.array([np.sqrt(np.mean(e**2)) for e in errs])
    i = int(np.nonzero(rmse <= rmse.min() * 1.05)[0].max())
    return float(LAMBDAS[i]), errs[i]


def fit(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> GazeModel:
    """Fit a GazeModel.

    x:      (N, >=N_FEATURES) cleaned frames (feature columns first; aux columns,
            if present, are used only for the blink thresholds).
    y:      (N, 2) target positions, normalised to the screen.
    groups: (N,) target id per frame.

    Each target counts once, as the mean of its frames: frames within a
    fixation are near-copies of each other, and treating them as separate
    evidence only hides how few independent points there really are.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    ids = np.unique(groups)
    if len(ids) < MIN_TARGETS:
        raise CalibrationError("Too few usable calibration points - your eyes were not visible for most of them.")
    t = np.array([x[groups == g, : ft.N_FEATURES].mean(axis=0) for g in ids])  # one row per target
    ty = np.array([y[groups == g].mean(axis=0) for g in ids])
    pitch_ref = float(np.median(t[:, ft.F["pitch"]]))
    ty_eye = ty.copy()
    ty_eye[:, 1] += PITCH_GAIN * (t[:, ft.F["pitch"]] - pitch_ref)  # what the eyes alone account for

    keep = np.ones(len(ids), dtype=bool)
    max_drop = max(1, len(ids) // 6)
    while True:
        mean = np.zeros(ft.N_FEATURES)
        std = np.ones(ft.N_FEATURES)
        used = sorted(set(_COLS[0]) | set(_COLS[1]))
        mean[used] = t[keep][:, used].mean(axis=0)
        std[used] = np.maximum(t[keep][:, used].std(axis=0), 1e-6)
        z = (t - mean) / std
        lam, err = [0.0, 0.0], [None, None]
        for dim in (0, 1):
            lam[dim], err[dim] = _choose(z[keep][:, _COLS[dim]], ty_eye[keep, dim])
        # A target the others disagree with badly was most likely not being
        # looked at (eyes still travelling, or wide open at the very start).
        e = np.abs(err[1])
        worst = int(np.argmax(e))
        dropped = int((~keep).sum())
        if dropped < max_drop and keep.sum() > MIN_TARGETS and e[worst] > max(0.16, 2.5 * float(np.median(e))):
            keep[np.nonzero(keep)[0][worst]] = False
            continue
        break

    w = np.zeros((2, ft.N_FEATURES))
    b = np.zeros(2)
    for dim in (0, 1):
        coef, b[dim] = _ridge(z[keep][:, _COLS[dim]], ty_eye[keep, dim], lam[dim])
        w[dim, _COLS[dim]] = coef

    blink_thr, aperture_min, aperture_closed = 0.6, 0.02, 0.01
    if x.shape[1] >= ft.N_FEATURES + ft.N_AUX:
        blink = x[:, ft.N_FEATURES + ft.A["blink"]]
        aperture = x[:, ft.N_FEATURES + ft.A["aperture"]]
        # How closed the eyes legitimately get while still looking at the screen.
        worst_blink = max(float(np.median(blink[groups == g])) for g in ids)
        least_open = min(float(np.median(aperture[groups == g])) for g in ids)
        blink_thr = float(np.clip(worst_blink + 0.22, 0.35, 0.92))
        aperture_min = 0.55 * least_open
        aperture_closed = 0.33 * least_open

    return GazeModel(
        mean=mean,
        std=std,
        w=w,
        b=b,
        pitch_ref=pitch_ref,
        blink_thr=blink_thr,
        aperture_min=aperture_min,
        aperture_closed=aperture_closed,
        cv_rmse=(float(np.sqrt(np.mean(err[0] ** 2))), float(np.sqrt(np.mean(err[1] ** 2)))),
        lam=(lam[0], lam[1]),
        created=time.time(),
        n_targets=int(keep.sum()),
        n_dropped=int((~keep).sum()),
    )
