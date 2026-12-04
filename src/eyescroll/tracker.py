"""Camera worker process: camera -> MediaPipe FaceLandmarker -> feature records.

Runs as its own process (`python -m eyescroll.tracker --fd N`) so that frame
decoding and inference can never stall the app's scroll loop. It writes fixed
size binary records (see features.py) to the given file descriptor and exits
when the reader goes away.

Exit codes:  3 camera permission denied   4 camera could not be opened
             5 camera stopped delivering frames   6 model file missing
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from . import features as ft

EXIT_DENIED = 3
EXIT_NO_CAMERA = 4
EXIT_STALLED = 5
EXIT_NO_MODEL = 6

MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"


def log(*args) -> None:
    print("[tracker]", *args, file=sys.stderr, flush=True)


def camera_permission() -> bool:
    """Make sure this process may use the camera, prompting once if needed."""
    try:
        import AVFoundation as AV
    except Exception as exc:  # pragma: no cover - PyObjC missing
        log("AVFoundation unavailable, skipping permission check:", exc)
        return True
    status = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo)
    if status == 3:  # authorized
        return True
    if status in (1, 2):  # restricted / denied
        return False
    done = threading.Event()
    granted = [False]

    def handler(ok):
        granted[0] = bool(ok)
        done.set()

    log("requesting camera access (answer the macOS prompt)...")
    AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(AV.AVMediaTypeVideo, handler)
    done.wait(120)
    return granted[0]


def disable_center_stage() -> None:
    """Center Stage re-frames the picture as you move, which would look like
    head motion to the model. Take control of it for this process and turn it off."""
    try:
        import AVFoundation as AV

        AV.AVCaptureDevice.setCenterStageControlMode_(AV.AVCaptureCenterStageControlModeApp)
        AV.AVCaptureDevice.setCenterStageEnabled_(False)
    except Exception as exc:
        log("could not disable Center Stage:", exc)


def pick_camera(requested: str) -> int:
    """Index to hand to OpenCV. 'auto' prefers the built-in camera.

    OpenCV numbers cameras by sorting them on their unique ID, so the same
    order is rebuilt here to find the built-in one when several are attached
    (an iPhone Continuity Camera would otherwise often win index 0).
    """
    if requested != "auto":
        return int(requested)
    try:
        import AVFoundation as AV

        types = [AV.AVCaptureDeviceTypeBuiltInWideAngleCamera]
        for name in ("AVCaptureDeviceTypeExternal", "AVCaptureDeviceTypeContinuityCamera"):
            if hasattr(AV, name):
                types.append(getattr(AV, name))
        session = AV.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
            types, AV.AVMediaTypeVideo, 0
        )
        devices = sorted(session.devices(), key=lambda d: str(d.uniqueID()))
        for i, d in enumerate(devices):
            log(f"camera {i}: {d.localizedName()}")
        for i, d in enumerate(devices):
            if d.deviceType() == AV.AVCaptureDeviceTypeBuiltInWideAngleCamera:
                if len(devices) > 1:
                    log(f"using camera {i} (built-in); override with --camera N")
                return i
    except Exception as exc:
        log("camera discovery failed, using index 0:", exc)
    return 0


def run(fd: int, camera: str, width: int, height: int, fps: int, preview: str | None) -> int:
    out = os.fdopen(fd, "wb", buffering=0)

    if not MODEL_PATH.exists():
        log("model file missing:", MODEL_PATH)
        return EXIT_NO_MODEL
    if not camera_permission():
        log("camera access denied")
        return EXIT_DENIED

    os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
    # MediaPipe imports matplotlib, which writes a font cache on first use.
    # Keep that with the app's other caches instead of in ~/.matplotlib. Inside
    # Eyescroll.app this has to be forced: the bundler points matplotlib at a
    # fresh temporary folder on every start, and rebuilding the cache each time
    # would hold up the camera by seconds.
    cache = Path.home() / "Library" / "Caches" / "eyescroll" / "matplotlib"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        if getattr(sys, "frozen", False) or "MPLCONFIGDIR" not in os.environ:
            os.environ["MPLCONFIGDIR"] = str(cache)
    except OSError:
        pass
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    disable_center_stage()
    index = pick_camera(camera)
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        log("could not open camera", index)
        return EXIT_NO_CAMERA
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
    )

    wanted = set(ft.BLENDSHAPES)
    t0 = time.monotonic()
    last_ts = -1
    failures = 0
    sent_info = False
    frames = 0
    saved_preview = False

    try:
        while True:
            ok, frame = cap.read()
            t_cap = time.monotonic()
            if not ok or frame is None:
                failures += 1
                if failures > 60:
                    log("camera stopped delivering frames")
                    return EXIT_STALLED
                time.sleep(0.02)
                continue
            failures = 0
            h, w = frame.shape[:2]
            if not sent_info:
                real_fps = cap.get(cv2.CAP_PROP_FPS) or fps
                log(f"camera {index}: {w}x{h} @ {real_fps:.0f} fps")
                out.write(ft.pack_record(ft.FLAG_INFO, t_cap, t_cap, [w, h, real_fps]))
                sent_info = True

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int((t_cap - t0) * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(image, ts)

            values = None
            if result.face_landmarks:
                pts = result.face_landmarks[0]
                lm = np.fromiter(
                    (c for q in pts for c in (q.x, q.y)), dtype=np.float32, count=len(pts) * 2
                ).reshape(-1, 2)
                blend = {}
                if result.face_blendshapes:
                    blend = {
                        c.category_name: c.score
                        for c in result.face_blendshapes[0]
                        if c.category_name in wanted
                    }
                matrix = None
                if result.facial_transformation_matrixes:
                    matrix = np.asarray(result.facial_transformation_matrixes[0])
                values = ft.extract(lm, blend, matrix, w, h)
                if preview and not saved_preview and frames >= 20 and values is not None:
                    _save_preview(cv2, frame, lm, preview)
                    saved_preview = True

            flags = ft.FLAG_FACE if values is not None else 0
            out.write(ft.pack_record(flags, t_cap, time.monotonic(), values))
            frames += 1
    except (BrokenPipeError, OSError):
        return 0  # the app went away
    except KeyboardInterrupt:
        return 0
    finally:
        cap.release()


def _save_preview(cv2, frame, lm, path: str) -> None:
    """Debug aid: write one frame with the eye landmarks drawn on it."""
    h, w = frame.shape[:2]
    img = frame.copy()
    groups = {
        (0, 255, 0): ft.R_UPPER + ft.R_LOWER + ft.L_UPPER + ft.L_LOWER,
        (0, 200, 255): (ft.R_OUTER, ft.R_INNER, ft.L_INNER, ft.L_OUTER),
        (0, 0, 255): ft.R_IRIS[:1] + ft.L_IRIS[:1],
    }
    for colour, idxs in groups.items():
        for i in idxs:
            cv2.circle(img, (int(lm[i, 0] * w), int(lm[i, 1] * h)), 2, colour, -1)
    cv2.imwrite(path, img)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="eyescroll camera worker")
    ap.add_argument("--fd", type=int, required=True, help="file descriptor to write records to")
    ap.add_argument("--camera", default="auto")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview", default=None, help="write one annotated frame to this path")
    args = ap.parse_args(argv)
    return run(args.fd, args.camera, args.width, args.height, args.fps, args.preview)


if __name__ == "__main__":
    sys.exit(main())
