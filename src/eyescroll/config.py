"""User settings and file locations."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .scroller import DEAD_ZONES, SPEEDS, ScrollParams

APP_NAME = "Eyescroll"
BUNDLE_ID = "com.kaikino.eyescroll"

# True when this is Eyescroll.app opened the normal way (Finder, Spotlight,
# `open`) rather than something started from a terminal. macOS files the camera
# and Accessibility permissions under whichever of the two it is, and an app
# has no terminal to print to.
AS_APP = bool(getattr(sys, "frozen", False)) and os.getppid() == 1
PERMISSION_HOLDER = APP_NAME if AS_APP else "your terminal app"

# EYESCROLL_HOME points settings and calibration somewhere else, to try things
# out without touching the real ones.
APP_DIR = Path(os.environ.get("EYESCROLL_HOME") or Path.home() / "Library" / "Application Support" / "eyescroll")
LOG_PATH = Path.home() / "Library" / "Logs" / "eyescroll.log"
SETTINGS_PATH = APP_DIR / "settings.json"
MODEL_PATH = APP_DIR / "calibration.json"
RECORDING_PATH = APP_DIR / "calibration-recording.npz"

# System-wide shortcuts. Option-Shift is two keys that sit under the thumb and
# little finger of one hand, and next to nothing else uses it: window managers
# take Option and Control-Option, apps take the Command combinations.
DEFAULT_KEYS = {
    "toggle": "option+shift+s",  # eye scrolling on / off
    "recentre": "option+shift+r",
    "calibrate": "option+shift+c",
    "overlay": "option+shift+g",  # show / hide the glass rail
    "stop": "option+shift+e",  # stop the whole app (camera off, nothing on screen) / start it again
}


@dataclass
class Settings:
    enabled: bool = True
    speed: str = "Medium"
    dead_zone: str = "Medium"
    reverse: bool = False
    pause_on_input: bool = True  # hold off while the mouse or keyboard is in use
    follow_window: bool = True  # zones follow the window under the pointer
    show_hud: bool = True  # the glass rail at the screen edge
    show_gaze: bool = False  # the glass lens at the estimated gaze point
    hud_side: str = "right"
    hud_y: float = 0.5  # rail centre, as a fraction of the screen height from the top
    keys: dict = field(default_factory=lambda: dict(DEFAULT_KEYS))  # "" switches one off

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(SETTINGS_PATH.read_text())
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in data.items() if k in known})
        if s.speed not in SPEEDS:
            s.speed = "Medium"
        if s.dead_zone not in DEAD_ZONES:
            s.dead_zone = "Medium"
        given = s.keys if isinstance(s.keys, dict) else {}
        s.keys = {name: given[name] if isinstance(given.get(name), str) else spec for name, spec in DEFAULT_KEYS.items()}
        return s

    def save(self) -> None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=1))

    def scroll_params(self) -> ScrollParams:
        top, bottom = DEAD_ZONES[self.dead_zone]
        return ScrollParams(
            dead_top=top, dead_bottom=bottom, max_speed=SPEEDS[self.speed], reverse=self.reverse
        )
