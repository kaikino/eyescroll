"""eyescroll: scroll whatever is under the pointer by looking at the top or bottom of the page."""

from __future__ import annotations

import argparse
import sys

__version__ = "0.1.1"


def doctor(camera: str) -> int:
    """Check permissions and run the tracker for a few seconds."""
    import time

    import numpy as np
    import Quartz
    from ApplicationServices import AXIsProcessTrusted

    from . import config
    from . import features as ft
    from .model import GazeModel
    from .source import EXIT_MESSAGES, TrackerSource

    ok = True
    can_post = bool(Quartz.CGPreflightPostEventAccess()) or bool(AXIsProcessTrusted())
    print(f"Accessibility (needed to scroll): {'granted' if can_post else 'NOT granted'}")
    if not can_post:
        ok = False
        print(f"  -> System Settings > Privacy & Security > Accessibility: enable {config.PERMISSION_HOLDER}")

    model = GazeModel.load(config.MODEL_PATH)
    if model is None:
        print("Calibration: none yet (eyescroll will run it on first start)")
    else:
        print(f"Calibration: {model.quality()}, vertical ±{model.cv_rmse[1] * 100:.1f}% of screen height")

    rows, state = [], {"exit": None, "info": None, "missed": 0}

    def on_sample(_tc, _td, values):
        if values is None:
            state["missed"] += 1
        else:
            rows.append((_tc, _td - _tc, values.copy()))

    src = TrackerSource(
        on_sample,
        lambda w, h, fps: state.update(info=(w, h, fps)),
        lambda code: state.update(exit=code),
        camera=camera,
    )
    print("Camera: starting (5 s test, look at the screen)...")
    src.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60 and state["exit"] is None:
        if rows and time.monotonic() - rows[0][0] > 5:
            break
        time.sleep(0.1)
    src.stop()
    if state["exit"] not in (None, 0):
        print("  FAILED:", EXIT_MESSAGES.get(state["exit"], f"worker exit code {state['exit']}"))
        return 1
    if state["info"]:
        print("  %dx%d at %.0f fps" % state["info"])
    if len(rows) < 30:
        print(f"  FAILED: face found in only {len(rows)} frames ({state['missed']} without). Check light and framing.")
        return 1
    t = np.array([r[0] for r in rows])
    v = np.stack([r[2] for r in rows])
    face_px = float(np.median(v[:, ft.N_FEATURES + ft.A["face_px"]]))
    print(
        f"  face tracked in {len(rows)}/{len(rows) + state['missed']} frames, "
        f"{1 / np.median(np.diff(t)):.0f} fps, {np.median([r[1] for r in rows]) * 1000:.0f} ms per frame"
    )
    print(f"  eyes are {face_px:.0f} px apart in the image" + ("  (small: sit closer for better accuracy)" if face_px < 150 else ""))
    in_frame = float(np.median(v[:, ft.N_FEATURES + ft.A["in_frame"]]))
    room = float(np.median(v[:, ft.N_FEATURES + ft.A["eye_room"]]))
    if in_frame < 0.9 or room < 0.35:
        ok = False
        print(
            f"  only {in_frame * 100:.0f}% of your face is inside the picture: eyescroll pauses while it is cut off.\n"
            "  Tilt the screen or sit so that your whole face is in the camera's view."
        )
    else:
        print("  your whole face is in the picture")
    print("All good." if ok else "Fix the items above, then run eyescroll.")
    return 0 if ok else 1


def open_at_login(choice: str) -> int:
    """Switch opening at login on or off, or say which it is."""
    from . import login

    if choice != "status":
        error = login.set_enabled(choice == "on")
        if error:
            print(f"Open at login: could not switch it {choice}: {error}", file=sys.stderr)
            return 1
    if not login.available():
        print("Open at login: only Eyescroll.app can do that, not a copy run from a terminal")
        return 1
    print(f"Open at login: {'on' if login.enabled() else 'off'}")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--tracker"]:  # Eyescroll.app starting itself as the camera worker
        from .tracker import main as worker

        return worker(argv[1:])
    ap = argparse.ArgumentParser(
        prog="eyescroll",
        description="Scroll by looking at the top or bottom of the page. Runs in the menu bar.",
    )
    ap.add_argument("--calibrate", action="store_true", help="run calibration at start even if one is saved")
    ap.add_argument("--camera", default="auto", help="camera index (default: the built-in camera)")
    ap.add_argument("--doctor", action="store_true", help="check permissions and the camera, then exit")
    ap.add_argument(
        "--open-at-login",
        choices=("on", "off", "status"),
        help="have Eyescroll.app open when you log in (the menu has the same switch), then exit",
    )
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args(argv)
    if args.open_at_login:
        return open_at_login(args.open_at_login)
    if args.doctor:
        return doctor(args.camera)
    from .app import run

    return run(camera=args.camera, calibrate=args.calibrate)


if __name__ == "__main__":
    sys.exit(main())
