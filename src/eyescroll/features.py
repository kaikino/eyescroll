"""Turn MediaPipe face landmarks into a compact gaze feature vector.

Everything here is plain numpy so it can run in the camera worker and be unit
tested without a camera.

The features are deliberately small in number and physically motivated. Each one
is something that actually moves when the eyes move up and down a screen:

* where the iris sits between the eye corners (the direct gaze signal),
* where the eyelids sit (the upper lid follows the eye down - on a laptop,
  where the camera looks down at the eyes, this is as strong a cue as the iris),
* MediaPipe's own "eye look" blendshapes (a learned, pose-normalised estimate),
* head pose and head position, so the model can undo the part of an iris
  shift that came from the head moving rather than the eyes.
"""

from __future__ import annotations

import struct

import numpy as np

# --- landmark indices (MediaPipe face mesh, 478 points with iris) -----------
# "R" is the subject's right eye, which is on the left of an unmirrored image.
R_OUTER, R_INNER = 33, 133
L_INNER, L_OUTER = 362, 263
R_IRIS = (468, 469, 470, 471, 472)
L_IRIS = (473, 474, 475, 476, 477)
# Central part of each lid; points next to the corners carry little lid motion.
R_UPPER = (161, 160, 159, 158, 157)
R_LOWER = (163, 144, 145, 153, 154)
L_UPPER = (388, 387, 386, 385, 384)
L_LOWER = (390, 373, 374, 380, 381)
NOSE_BRIDGE = 168
EYE_POINTS = (R_OUTER, R_INNER, L_INNER, L_OUTER) + R_IRIS + L_IRIS + R_UPPER + R_LOWER + L_UPPER + L_LOWER

NUM_LANDMARKS = 478

BLENDSHAPES = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
)

# Features the gaze model regresses on.
FEATURES = (
    "iris_y",  # iris below (+) / above (-) the eye-corner line, in inter-ocular units
    "iris_x",  # iris along the eye-corner line
    "lid_up",  # upper lid offset from the corner line (negative = above)
    "lid_lo",  # lower lid offset from the corner line
    "bs_down",  # blendshape: eyes looking down
    "bs_up",  # blendshape: eyes looking up
    "bs_horiz",  # blendshape: eyes looking to image-right minus image-left
    "bs_squint",
    "pitch",  # head rotation, radians
    "yaw",
    "roll",
    "face_x",  # head position in the image, relative to the centre, / image width
    "face_y",
    "face_scale",  # inter-ocular distance / image width (bigger = closer)
)
# Extra per-frame values that are not regressed on.
AUX = (
    "blink",  # mean eyeBlink blendshape
    "aperture",  # lid opening in inter-ocular units
    "face_px",  # inter-ocular distance in pixels (for diagnostics)
    "in_frame",  # share of the face mesh that lies inside the camera picture, 0..1
    "eye_room",  # from the eyes to the nearest picture edge, in inter-ocular units
)

N_FEATURES = len(FEATURES)
N_AUX = len(AUX)
F = {name: i for i, name in enumerate(FEATURES)}
A = {name: i for i, name in enumerate(AUX)}

# --- wire format between the camera worker and the app ----------------------
MAGIC = 0x45595343  # "EYSC"
FLAG_FACE = 1
FLAG_INFO = 2  # payload is (width, height, fps, ...) instead of features
_HEADER = struct.Struct("<IIdd")
_PAYLOAD = struct.Struct(f"<{N_FEATURES + N_AUX}f")
RECORD_SIZE = _HEADER.size + _PAYLOAD.size


def pack_record(flags: int, t_capture: float, t_done: float, values) -> bytes:
    vals = np.zeros(N_FEATURES + N_AUX, dtype=np.float32)
    if values is not None:
        v = np.asarray(values, dtype=np.float32)
        vals[: len(v)] = v
    return _HEADER.pack(MAGIC, flags, t_capture, t_done) + vals.tobytes()


def unpack_record(buf: bytes):
    """Return (flags, t_capture, t_done, values) or raise ValueError."""
    magic, flags, t_capture, t_done = _HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError("bad record magic")
    values = np.frombuffer(buf, dtype="<f4", count=N_FEATURES + N_AUX, offset=_HEADER.size)
    return flags, t_capture, t_done, values


def _euler(matrix: np.ndarray) -> tuple[float, float, float]:
    """Pitch, yaw, roll (radians) from a 4x4 transform. Scale is divided out."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(r, axis=0)
    norms[norms == 0] = 1.0
    r = r / norms
    sy = float(np.hypot(r[0, 0], r[1, 0]))
    pitch = float(np.arctan2(r[2, 1], r[2, 2]))
    yaw = float(np.arctan2(-r[2, 0], sy))
    roll = float(np.arctan2(r[1, 0], r[0, 0]))
    return pitch, yaw, roll


def extract(landmarks: np.ndarray, blend: dict[str, float], matrix, width: int, height: int):
    """Compute the feature + aux vector for one frame.

    landmarks: (478, 2+) array of MediaPipe normalised image coordinates.
    blend:     blendshape name -> score.
    matrix:    4x4 facial transformation matrix (or None).
    Returns a float32 array of length N_FEATURES + N_AUX, or None if the face
    geometry is degenerate.
    """
    if landmarks.shape[0] < NUM_LANDMARKS:
        return None
    p = landmarks[:, :2].astype(np.float64) * (float(width), float(height))

    # A 2-D face frame from the outer eye corners: `u` runs along the eye line
    # (image-right), `n` is perpendicular to it (image-down). Using the long
    # outer-corner baseline keeps the roll estimate and the scale stable.
    base = p[L_OUTER] - p[R_OUTER]
    scale = float(np.hypot(base[0], base[1]))
    if scale < 8.0:
        return None
    u = base / scale
    n = np.array([-u[1], u[0]])

    def eye(outer, inner, iris, upper, lower):
        mid = (p[outer] + p[inner]) * 0.5
        d_iris = p[list(iris)].mean(axis=0) - mid
        d_up = p[list(upper)].mean(axis=0) - mid
        d_lo = p[list(lower)].mean(axis=0) - mid
        return (
            float(d_iris @ u) / scale,
            float(d_iris @ n) / scale,
            float(d_up @ n) / scale,
            float(d_lo @ n) / scale,
        )

    rx, ry, rup, rlo = eye(R_OUTER, R_INNER, R_IRIS, R_UPPER, R_LOWER)
    lx, ly, lup, llo = eye(L_OUTER, L_INNER, L_IRIS, L_UPPER, L_LOWER)

    g = blend.get
    bs_down = 0.5 * (g("eyeLookDownLeft", 0.0) + g("eyeLookDownRight", 0.0))
    bs_up = 0.5 * (g("eyeLookUpLeft", 0.0) + g("eyeLookUpRight", 0.0))
    bs_horiz = 0.5 * (
        g("eyeLookOutLeft", 0.0)
        + g("eyeLookInRight", 0.0)
        - g("eyeLookInLeft", 0.0)
        - g("eyeLookOutRight", 0.0)
    )
    bs_squint = 0.5 * (g("eyeSquintLeft", 0.0) + g("eyeSquintRight", 0.0))
    blink = 0.5 * (g("eyeBlinkLeft", 0.0) + g("eyeBlinkRight", 0.0))

    pitch, yaw, roll = _euler(matrix) if matrix is not None else (0.0, 0.0, 0.0)
    if matrix is None:
        roll = float(np.arctan2(u[1], u[0]))

    centre = 0.25 * (p[R_OUTER] + p[R_INNER] + p[L_INNER] + p[L_OUTER])
    lid_up = 0.5 * (rup + lup)
    lid_lo = 0.5 * (rlo + llo)

    out = np.empty(N_FEATURES + N_AUX, dtype=np.float32)
    out[F["iris_y"]] = 0.5 * (ry + ly)
    out[F["iris_x"]] = 0.5 * (rx + lx)
    out[F["lid_up"]] = lid_up
    out[F["lid_lo"]] = lid_lo
    out[F["bs_down"]] = bs_down
    out[F["bs_up"]] = bs_up
    out[F["bs_horiz"]] = bs_horiz
    out[F["bs_squint"]] = bs_squint
    out[F["pitch"]] = pitch
    out[F["yaw"]] = yaw
    out[F["roll"]] = roll
    out[F["face_x"]] = (centre[0] - width * 0.5) / width
    out[F["face_y"]] = (centre[1] - height * 0.5) / width
    out[F["face_scale"]] = scale / width
    out[N_FEATURES + A["blink"]] = blink
    out[N_FEATURES + A["aperture"]] = lid_lo - lid_up
    out[N_FEATURES + A["face_px"]] = scale
    # How much of the face the camera really sees. MediaPipe goes on reporting
    # a whole mesh while part of the face is outside the picture and guesses
    # the rest, and the eye landmarks get worse with every bit it has to guess.
    xy = landmarks[:, :2]
    inside = (xy[:, 0] >= 0.0) & (xy[:, 0] <= 1.0) & (xy[:, 1] >= 0.0) & (xy[:, 1] <= 1.0)
    eyes = p[list(EYE_POINTS)]
    room = min(eyes[:, 0].min(), width - eyes[:, 0].max(), eyes[:, 1].min(), height - eyes[:, 1].max())
    out[N_FEATURES + A["in_frame"]] = float(inside.mean())
    out[N_FEATURES + A["eye_room"]] = float(room) / scale
    if not np.all(np.isfinite(out)):
        return None
    return out
