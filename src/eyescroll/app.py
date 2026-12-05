"""The menu-bar app: wires camera -> gaze -> scroll, and owns the UI."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import objc
import Quartz
from AppKit import (
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBeep,
    NSCursor,
    NSEvent,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSStatusBar,
    NSVariableStatusItemLength,
    NSWorkspace,
    NSWorkspaceDidActivateApplicationNotification,
    NSWorkspaceScreensDidSleepNotification,
    NSWorkspaceScreensDidWakeNotification,
)
from ApplicationServices import AXIsProcessTrusted
from Foundation import NSDistributedNotificationCenter, NSObject, NSProcessInfo, NSRunLoop, NSRunLoopCommonModes, NSTimer

from . import calibration as cal
from . import config, hud, login, ui
from . import features as ft
from .gaze import EDGE, NO_FACE, Gaze, GazePipeline
from .hotkeys import HotKeys, parse
from .model import GazeModel
from .scroller import DEAD_ZONES, SPEEDS, ScrollController, ScrollEmitter
from .source import EXIT_MESSAGES, TrackerSource

FULL = (0.0, 0.0, 1.0, 1.0)  # left, top, right, bottom of the whole screen
MIN_PAGE = 0.5  # a "page" is never treated as shorter than half the screen
ACCESSIBILITY_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
CAMERA_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"
AWAY = {  # why scrolling is paused although the camera is fine
    NO_FACE: "Paused - no face in view",
    EDGE: "Paused - face partly outside the camera's view",
}


def log(*args) -> None:
    print("[eyescroll]", *args, file=sys.stderr, flush=True)


def camera_undecided() -> bool:
    """True if macOS has not yet asked whether eyescroll may use the camera."""
    try:
        import AVFoundation as AV

        return AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo) == 0
    except Exception:
        return False


class App(NSObject):
    # ------------------------------------------------------------------ setup
    def applicationDidFinishLaunching_(self, _note):
        self.settings = config.Settings.load()
        try:
            self.settings.save()  # so the file lists everything that can be changed by hand (the shortcuts)
        except OSError as exc:
            log("could not write settings:", exc)
        self.model = GazeModel.load(config.MODEL_PATH)
        self.pipeline = GazePipeline(self.model)
        self.pipe_lock = threading.Lock()
        self.controller = ScrollController(self.settings.scroll_params())
        self.emitter = ScrollEmitter()
        self.gaze: Gaze | None = None
        self.session: cal.CalibrationSession | None = None
        self.cal_window = self.cal_view = self.cal_timer = None
        self.cal_keys: list = []
        self.cal_phase = None
        self.recentering = False
        self.recenter_t0 = 0.0
        self.recenter_samples: list = []
        self.frames = 0
        self.fps = 0.0
        self.last_frame_t = 0.0
        self.worker_error = ""
        self.camera_denied = False
        self.awaiting_camera = False
        self.stopped = False  # stopped by hand: camera off, nothing on screen, still in the menu bar
        self._away_logged = ""
        self.stopped_t = 0.0
        self.can_post = self.emitter.can_post() or bool(AXIsProcessTrusted())
        self.last_target = 0.0
        self.rect = FULL
        self._rect_t = 0.0
        self._rect_mouse = None
        self._rect_dirty = True
        self._busy = False
        self._busy_checked = 0.0
        self._wheel_ok = None  # do hardware-scroll timestamps exclude our own events?
        self._wheel_votes = 0
        self._posted_t = 0.0

        # Shortcuts first: the menu and the overlay only advertise the ones that took.
        self.hotkeys = HotKeys()
        self.keys = {}  # action name -> Combo
        for name, action in (
            ("toggle", self.toggle_enabled),
            ("recentre", self.recenter),
            ("calibrate", self.start_calibration),
            ("overlay", self.toggle_hud),
            ("stop", self.toggle_stopped),
        ):
            spec = self.settings.keys.get(name, "")
            if not spec:
                continue
            try:
                combo = parse(spec)
            except ValueError as exc:
                log(f"shortcut for {name} in settings.json: {exc}; using {config.DEFAULT_KEYS[name]}")
                combo = parse(config.DEFAULT_KEYS[name])
            if self.hotkeys.register(combo.key, combo.modifiers, action) is None:
                log(f"shortcut {combo.label} ({name}) is already in use; use the menu instead")
            else:
                self.keys[name] = combo

        self.screen = ui.calibration_screen()
        self.overlay = ui.Overlay(self.screen)
        self.rail = hud.GlassRail(
            self.screen,
            self.settings.hud_side,
            self.settings.hud_y,
            keys={
                "power": self.key_label("toggle"),
                "recentre": self.key_label("recentre"),
                "calibrate": self.key_label("calibrate"),
            },
            actions={
                "power": self.toggle_enabled,
                "recentre": self.recenter,
                "calibrate": self.start_calibration,
                "speed": self.cycle_speed,
                "lens": self.toggle_gaze,
            },
            on_moved=self.rail_moved,
        )
        self.rail.set_visible(self.settings.show_hud, animate=False)
        self.build_menu()

        self._activity = None  # see stay_awake
        self.resting = False

        NSWorkspace.sharedWorkspace().notificationCenter().addObserver_selector_name_object_(
            self, "appActivated:", NSWorkspaceDidActivateApplicationNotification, None
        )

        # No reason to keep the camera on when nobody can be looking at the screen.
        centre = NSWorkspace.sharedWorkspace().notificationCenter()
        centre.addObserver_selector_name_object_(self, "screenSlept:", NSWorkspaceScreensDidSleepNotification, None)
        centre.addObserver_selector_name_object_(self, "screenWoke:", NSWorkspaceScreensDidWakeNotification, None)
        shared = NSDistributedNotificationCenter.defaultCenter()
        shared.addObserver_selector_name_object_(self, "screenSlept:", "com.apple.screenIsLocked", None)
        shared.addObserver_selector_name_object_(self, "screenWoke:", "com.apple.screenIsUnlocked", None)

        self.source = None
        self._tick_error_t = 0.0
        # First run: get the camera question answered before anything else goes
        # on screen. The calibration window sits above everything, including
        # the system's prompt, and would leave you staring at "no face".
        self.awaiting_camera = camera_undecided()
        if self.awaiting_camera:
            import AVFoundation as AV

            AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AV.AVMediaTypeVideo,
                lambda ok: self.performSelectorOnMainThread_withObject_waitUntilDone_("cameraAnswered:", bool(ok), False),
            )
        elif self.screen_in_use():
            self.start_tracker()
        else:
            self.resting = True

        try:
            self.link = self.screen.displayLinkWithTarget_selector_(self, "tick:")
            self.link.addToRunLoop_forMode_(NSRunLoop.mainRunLoop(), NSRunLoopCommonModes)
        except Exception as exc:  # pre-macOS 14: fall back to a plain timer
            log("display link unavailable, using a 120 Hz timer:", exc)
            self.link = None
            t = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(1 / 120, self, "tick:", None, True)
            NSRunLoop.mainRunLoop().addTimer_forMode_(t, NSRunLoopCommonModes)

        st = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(1.0, self, "status:", None, True)
        NSRunLoop.mainRunLoop().addTimer_forMode_(st, NSRunLoopCommonModes)

        self._asked_access = False
        if not self.awaiting_camera:
            self.begin()
        what = {
            "toggle": "on/off",
            "recentre": "re-centre",
            "calibrate": "calibrate",
            "overlay": "show/hide the overlay",
            "stop": "stop/start everything",
        }
        keys = ", ".join(f"{combo.label} {what[name]}" for name, combo in self.keys.items())
        log(f"running - {keys}" if keys else "running - no shortcuts, use the menu-bar eye")

    @objc.python_method
    def begin(self):
        """Calibrate if there is nothing to go on yet, then ask for the permission to scroll."""
        if self.model is None or getattr(self, "force_calibration", False):
            self.start_calibration()  # the permission prompt follows, so it is not hidden behind this
        else:
            log(f"loaded calibration ({self.model.quality()}, ±{self.model.cv_rmse[1] * 100:.0f}% of screen height)")
            self.request_access()

    def cameraAnswered_(self, granted):
        self.awaiting_camera = False
        if not granted:
            self.camera_denied = True
            self.worker_error = EXIT_MESSAGES[3]
            log(self.worker_error)
            self.refresh_menu()
            return
        running = self.source is not None and self.source.proc is not None and self.source.proc.poll() is None
        if self.screen_in_use():
            if not running:
                self.start_tracker()
        else:
            self.resting = True
        self.begin()

    def applicationShouldHandleReopen_hasVisibleWindows_(self, _app, _visible):
        # Opened again while already running: there is no window to bring
        # forward, so start it if it was stopped, and at least make sure the
        # overlay is not hidden.
        if self.stopped:
            self.toggle_stopped()
        elif not self.settings.show_hud:
            self.toggle_hud()
        return False

    @objc.python_method
    def key_label(self, name: str) -> str:
        """The shortcut for an action as macOS writes it, or '' if it has none."""
        combo = self.keys.get(name)
        return combo.label if combo else ""

    @objc.python_method
    def request_access(self):
        """Ask (once) for the permission that lets eyescroll post scroll events."""
        if self.can_post or self._asked_access:
            return
        self._asked_access = True
        Quartz.CGRequestPostEventAccess()
        log(
            "Scrolling needs Accessibility access: System Settings > Privacy & Security > Accessibility, "
            f"switch on {config.PERMISSION_HOLDER}. eyescroll picks it up by itself, no restart needed."
        )

    @objc.python_method
    def stay_awake(self, on: bool):
        """While the camera is live, timers must fire on time even though this
        app never comes to the front. The same claim keeps the Mac from going
        to sleep by itself, so it is given back whenever the camera is off."""
        info = NSProcessInfo.processInfo()
        if on and self._activity is None:
            self._activity = info.beginActivityWithOptions_reason_(
                0x00FFFFFF | 0xFF00000000, "eye tracking"  # user initiated | latency critical
            )
        elif not on and self._activity is not None:
            info.endActivity_(self._activity)
            self._activity = None

    @objc.python_method
    def start_tracker(self):
        self.stay_awake(True)
        self.worker_error = ""
        self.source = TrackerSource(
            self.on_sample, self.on_info, self.on_worker_exit, camera=getattr(self, "camera", "auto")
        )
        self.source.start()

    def restartTracker_(self, _timer):
        if self.resting or self.stopped:
            return
        if self.source is None or self.source.proc is None or self.source.proc.poll() is not None:
            self.start_tracker()

    @objc.python_method
    def screen_in_use(self) -> bool:
        session = Quartz.CGSessionCopyCurrentDictionary() or {}
        asleep = bool(Quartz.CGDisplayIsAsleep(Quartz.CGMainDisplayID()))
        return not asleep and not session.get("CGSSessionScreenIsLocked", False)

    def screenSlept_(self, _note):
        if self.resting or self.stopped:
            return
        self.resting = True
        if self.source:
            self.source.stop()
        self.stay_awake(False)
        self.gaze = None
        self.controller.reset()
        log("screen asleep or locked - camera off")

    def screenWoke_(self, _note):
        # Waking to the lock screen does not count; the unlock notification follows.
        if self.stopped or not self.resting or not self.screen_in_use():
            return
        self.resting = False
        with self.pipe_lock:
            self.pipeline.reset()
        self.start_tracker()
        log("screen back - camera on")

    def toggleStopped_(self, _s):
        self.toggle_stopped()

    @objc.python_method
    def toggle_stopped(self):
        """Stop everything short of quitting - camera off, nothing on screen,
        only the menu-bar eye and this shortcut left - or start again."""
        if self.awaiting_camera:
            NSBeep()  # macOS is still asking about the camera: that comes first
            return
        if not self.stopped:
            if self.session is not None:
                self.end_calibration()
            if self.recentering:
                with self.pipe_lock:
                    self.recentering = False
                self.overlay.show_centre(False)
            self.stopped, self.stopped_t = True, time.monotonic()
            self.resting = False
            if self.source:
                self.source.stop()
            self.stay_awake(False)
            self.gaze = None
            self.controller.reset()
            self.rail.set_visible(False)
            key = self.key_label("stop")
            log("stopped - camera off" + (f"; {key} starts it again" if key else ""))
        else:
            self.stopped = False
            self.rail.set_visible(self.settings.show_hud)
            if self.link is not None:
                self.link.setPaused_(False)
            if self.screen_in_use():
                with self.pipe_lock:
                    self.pipeline.reset()
                self.start_tracker()
            else:
                self.resting = True
            log("started again")
        self.m_status.setTitle_(self.problem(time.monotonic()) or "Starting camera...")
        self.refresh_menu()  # the menu says which it is straight away

    @objc.python_method
    def live(self) -> bool:
        """False, with a beep, while stopped: nothing but starting works then."""
        if self.stopped:
            NSBeep()
        return not self.stopped

    def applicationWillTerminate_(self, _note):
        if self.source:
            self.source.stop()
        self.hotkeys.unregister_all()
        NSCursor.unhide()

    # ------------------------------------------------------------------- menu
    @objc.python_method
    def build_menu(self):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        menu = NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)

        def add(title, action=None, key="", parent=menu, obj=None):
            char, mask = self.keys[key].menu_equivalent if key in self.keys else ("", 0)
            it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, char)
            if action:
                it.setTarget_(self)
            else:
                it.setEnabled_(False)
            if char:
                it.setKeyEquivalentModifierMask_(mask)
            if obj is not None:
                it.setRepresentedObject_(obj)
            parent.addItem_(it)
            return it

        self.m_status = add("Starting camera...")
        self.m_access = add("Grant Accessibility access...", "openAccessibility:")
        self.m_camera = add("Allow camera access...", "openCamera:")
        menu.addItem_(NSMenuItem.separatorItem())
        self.m_enabled = add("Scroll with my eyes", "toggleEnabled:", "toggle")
        m_calibrate = add("Calibrate...", "calibrate:", "calibrate")
        m_recentre = add("Re-centre (look at the dot)", "recentre:", "recentre")
        menu.addItem_(NSMenuItem.separatorItem())

        self.m_speed = {}
        sub = NSMenu.alloc().init()
        for name in SPEEDS:
            self.m_speed[name] = add(name, "setSpeed:", parent=sub, obj=name)
        add("Speed").setSubmenu_(sub)
        menu.itemArray()[-1].setEnabled_(True)

        self.m_dead = {}
        sub = NSMenu.alloc().init()
        for name in DEAD_ZONES:
            self.m_dead[name] = add(name, "setDeadZone:", parent=sub, obj=name)
        add("Resting zone in the middle").setSubmenu_(sub)
        menu.itemArray()[-1].setEnabled_(True)

        self.m_reverse = add("Reverse direction", "toggleReverse:")
        self.m_pause = add("Pause while using mouse or keyboard", "togglePause:")
        self.m_follow = add("Zones follow the window under the pointer", "toggleFollow:")
        menu.addItem_(NSMenuItem.separatorItem())
        self.m_hud = add("Show overlay", "toggleHud:", "overlay")
        self.m_gaze = add("Show gaze lens", "toggleGaze:")
        menu.addItem_(NSMenuItem.separatorItem())
        self.m_login = None
        if login.available():  # only Eyescroll.app: see login.py
            self.m_login = add("Open at login", "toggleLogin:")
            menu.addItem_(NSMenuItem.separatorItem())
            menu.setDelegate_(self)
        self.m_stop = add("Stop eyescroll", "toggleStopped:", "stop")
        self.m_live = [self.m_enabled, m_calibrate, m_recentre, self.m_hud, self.m_gaze]  # no use while stopped
        add("Quit eyescroll", "quit:")
        self.item.setMenu_(menu)
        self.refresh_menu()

    def menuNeedsUpdate_(self, _menu):
        # Asked each time the menu opens: System Settings can change it too.
        if self.m_login is not None:
            self.m_login.setState_(1 if login.enabled() else 0)

    def toggleLogin_(self, _s):
        error = login.set_enabled(not login.enabled())
        if error:
            log("open at login:", error)
            NSBeep()
            login.open_settings()

    @objc.python_method
    def refresh_menu(self):
        s = self.settings
        self.m_enabled.setState_(1 if s.enabled else 0)
        for name, it in self.m_speed.items():
            it.setState_(1 if name == s.speed else 0)
        for name, it in self.m_dead.items():
            it.setState_(1 if name == s.dead_zone else 0)
        self.m_reverse.setState_(1 if s.reverse else 0)
        self.m_pause.setState_(1 if s.pause_on_input else 0)
        self.m_follow.setState_(1 if s.follow_window else 0)
        self.m_hud.setState_(1 if s.show_hud else 0)
        self.m_gaze.setState_(1 if s.show_gaze else 0)
        self.m_access.setHidden_(self.can_post)
        self.m_camera.setHidden_(not self.camera_denied)
        self.m_stop.setTitle_("Start eyescroll" if self.stopped else "Stop eyescroll")
        for it in self.m_live:
            it.setEnabled_(not self.stopped)
        working = s.enabled and self.model is not None and self.can_post and not self.worker_error and not self.stopped
        working = working and not self.away(time.monotonic())
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            "eye" if working else "eye.slash", "eyescroll"
        )
        if image is not None:
            image.setTemplate_(True)
            self.item.button().setImage_(image)
        else:
            self.item.button().setTitle_("eye" if working else "eye off")

    @objc.python_method
    def apply_settings(self):
        self.settings.save()
        self.controller.p = self.settings.scroll_params()
        self._rect_dirty = True
        self.refresh_menu()

    def toggleEnabled_(self, _s):
        self.toggle_enabled()

    @objc.python_method
    def toggle_enabled(self):
        if not self.live():
            return
        self.settings.enabled = not self.settings.enabled
        self.apply_settings()

    def setSpeed_(self, sender):
        self.settings.speed = str(sender.representedObject())
        self.apply_settings()

    def setDeadZone_(self, sender):
        self.settings.dead_zone = str(sender.representedObject())
        self.apply_settings()

    def toggleReverse_(self, _s):
        self.settings.reverse = not self.settings.reverse
        self.apply_settings()

    def togglePause_(self, _s):
        self.settings.pause_on_input = not self.settings.pause_on_input
        self.apply_settings()

    def toggleFollow_(self, _s):
        self.settings.follow_window = not self.settings.follow_window
        self.apply_settings()

    def toggleGaze_(self, _s):
        self.toggle_gaze()

    @objc.python_method
    def toggle_gaze(self):
        self.settings.show_gaze = not self.settings.show_gaze
        self.apply_settings()

    def toggleHud_(self, _s):
        self.toggle_hud()

    @objc.python_method
    def toggle_hud(self):
        if not self.live():
            return
        self.settings.show_hud = not self.settings.show_hud
        self.rail.set_visible(self.settings.show_hud)
        self.apply_settings()

    @objc.python_method
    def cycle_speed(self):
        names = list(SPEEDS)
        self.settings.speed = names[(names.index(self.settings.speed) + 1) % len(names)]
        self.apply_settings()

    @objc.python_method
    def rail_moved(self, side, y):
        self.settings.hud_side, self.settings.hud_y = side, y
        self.settings.save()

    @objc.python_method
    def problem(self, now) -> str:
        """Why eye scrolling cannot work right now, or '' if it can."""
        if self.stopped:
            key = self.key_label("stop")
            return f"Stopped - press {key} to start" if key else "Stopped - choose Start in this menu"
        if self.resting:
            return "Paused while the screen is off"
        if self.awaiting_camera:
            return "Waiting for you to allow the camera"
        if self.worker_error:
            return self.worker_error
        if now - self.last_frame_t > 1.5:
            return "Waiting for the camera..."
        if self.model is None:
            key = self.key_label("calibrate")
            return f"Not calibrated yet - press {key}" if key else "Not calibrated yet - choose Calibrate in the menu"
        if not self.can_post:
            return "Needs Accessibility access to scroll"
        return self.away(now) if self.settings.enabled else ""

    @objc.python_method
    def away(self, now) -> str:
        """Paused for want of a (whole) face - once that has lasted a moment,
        so that a dropped frame does not flash a warning - or ''."""
        g = self.gaze
        if g is None or g.valid or now - self.pipeline.last_good_t < 1.0:
            return ""
        return AWAY.get(g.state, "")

    def openAccessibility_(self, _s):
        subprocess.Popen(["open", ACCESSIBILITY_URL])

    def openCamera_(self, _s):
        subprocess.Popen(["open", CAMERA_URL])

    def calibrate_(self, _s):
        self.start_calibration()

    def recentre_(self, _s):
        self.recenter()

    def quit_(self, _s):
        NSApp.terminate_(None)

    def appActivated_(self, _note):
        self._rect_dirty = True

    def status_(self, _timer):
        now = time.monotonic()
        self.fps, self.frames = float(self.frames), 0
        if not self.can_post:
            self.can_post = bool(AXIsProcessTrusted()) or self.emitter.can_post()
            if self.can_post:
                log("Accessibility access granted - scrolling is live")
        g = self.gaze
        away = self.away(now)
        if self.stopped or self.resting:
            self._away_logged = ""
        elif away != self._away_logged:  # in the log too: "why did it not scroll just then?"
            self._away_logged = away
            log(away if away else "face back in view - carrying on")
        text = self.problem(now)
        if not text and (g is None or not g.valid):
            text = self.away(now) or f"No eyes in view  ·  {self.fps:.0f} fps"
        elif not text:
            text = f"Tracking  ·  {self.fps:.0f} fps  ·  gaze at {min(max(g.y, 0), 1) * 100:.0f}% down"
        self.m_status.setTitle_(text)
        self.refresh_menu()

    # --------------------------------------------------------- camera frames
    @objc.python_method
    def on_info(self, width, height, fps):
        log(f"camera running at {width}x{height}, {fps:.0f} fps")

    @objc.python_method
    def on_sample(self, t_cap, _t_done, values):
        """Reader thread: one call per camera frame."""
        self.frames += 1
        self.last_frame_t = t_cap
        session = self.session
        if session is not None:
            session.add_sample(t_cap, values)
        with self.pipe_lock:
            self.gaze = self.pipeline.push(t_cap, values)
            if self.recentering and values is not None and t_cap - self.recenter_t0 > 0.6:
                if self.pipeline.lids(values) == 0:
                    self.recenter_samples.append(self.model.predict_raw(values))

    @objc.python_method
    def on_worker_exit(self, code):
        self.worker_error = EXIT_MESSAGES.get(code, f"The camera worker stopped (code {code}).")
        self.camera_denied = code == 3
        log(self.worker_error)
        if code not in (3, 6):  # anything but "denied"/"broken install" may come back by itself
            self.performSelectorOnMainThread_withObject_waitUntilDone_("scheduleRestart:", None, False)
        else:
            self.performSelectorOnMainThread_withObject_waitUntilDone_("cameraGone:", None, False)

    def cameraGone_(self, _obj):
        self.stay_awake(False)  # no camera to wait for: let the Mac sleep as usual

    def scheduleRestart_(self, _obj):
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            4.0, self, "restartTracker:", None, False
        )

    @objc.python_method
    def set_model(self, model):
        with self.pipe_lock:
            self.model = model
            self.pipeline.set_model(model)
            self.gaze = None
        self.controller.reset()

    # -------------------------------------------------------- the scroll loop
    def tick_(self, link):
        try:
            self.frame(link)
        except Exception:
            # An exception escaping into the display link would vanish without
            # a trace and leave the app looking alive but doing nothing.
            now = time.monotonic()
            if now - self._tick_error_t > 5.0:
                self._tick_error_t = now
                import traceback

                traceback.print_exc()

    @objc.python_method
    def frame(self, link):
        """Once per display refresh: decide how far to scroll and post it."""
        now = time.monotonic()
        dt = 1 / 120
        if self.link is not None:
            target = link.targetTimestamp()
            if 0.0 < target - self.last_target < 0.1:
                dt = target - self.last_target
            self.last_target = target
        else:
            if 0.0 < now - self.last_target < 0.1:
                dt = now - self.last_target
            self.last_target = now

        s = self.settings
        if self.stopped:
            # Let the overlay finish sliding away, then stop drawing altogether.
            p = self.controller.p
            self.overlay.update(dt, None, False)
            self.rail.update(
                dt,
                hud.HudState(
                    enabled=False, problem="", gaze=None, speed=0.0, paused=False,
                    dead=(p.dead_top, p.dead_bottom), speed_name=s.speed, lens=False,
                ),
            )
            if self.link is not None and now - self.stopped_t > 1.5:
                self.link.setPaused_(True)
            return
        g = self.gaze
        fresh = g is not None and g.valid and now - g.t < 0.5
        calibrating = self.session is not None
        idle = calibrating or self.recentering
        ready = s.enabled and self.model is not None and self.can_post and not idle
        paused = ready and s.pause_on_input and self.input_busy(now)
        self.refresh_rect(now)
        left, top, right, bottom = self.rect
        xy = ((g.x - left) / (right - left), (g.y - top) / (bottom - top)) if fresh else None

        c = self.controller
        points = c.update(now, dt, xy, ready and not paused)
        if points:
            self.emitter.scroll(points)
            self._posted_t = now

        if calibrating:
            return  # the calibration screen covers everything
        self.overlay.update(dt, (g.x, g.y) if fresh else None, s.show_gaze and not self.recentering)
        self.rail.update(
            dt,
            hud.HudState(
                enabled=s.enabled,
                problem=self.problem(now),
                gaze=xy[1] if xy is not None else None,
                speed=c.v / c.p.max_speed,
                paused=paused,
                dead=(c.p.dead_top, c.p.dead_bottom),
                speed_name=s.speed,
                lens=s.show_gaze,
            ),
        )

    @objc.python_method
    def input_busy(self, now) -> bool:
        """True while the user is working the mouse, keyboard or trackpad."""
        if now - self._busy_checked > 0.03:
            self._busy_checked = now
            since = Quartz.CGEventSourceSecondsSinceLastEventType
            hid = Quartz.kCGEventSourceStateHIDSystemState
            mouse = min(
                since(hid, Quartz.kCGEventMouseMoved),
                since(hid, Quartz.kCGEventLeftMouseDown),
                since(hid, Quartz.kCGEventLeftMouseDragged),
            )
            wheel = since(hid, Quartz.kCGEventScrollWheel)
            # Manual scrolling should win over eye scrolling - but only if the
            # system's "last scroll" clock ignores the events eyescroll itself
            # posts, or it would pause on its own output. Check that once,
            # while posting, instead of assuming it.
            if self._wheel_ok is None and now - self._posted_t < 0.02:
                self._wheel_votes += 1 if wheel > 0.25 else -1
                if abs(self._wheel_votes) >= 8:
                    self._wheel_ok = self._wheel_votes > 0
            self._busy = (
                mouse < 0.6
                or since(hid, Quartz.kCGEventKeyDown) < 1.0
                or (self._wheel_ok is True and wheel < 0.7)
            )
        return self._busy

    @objc.python_method
    def refresh_rect(self, now):
        """Keep self.rect on the window under the pointer. The lookup costs a
        few ms, so it only runs when something could have changed - which is
        also when scrolling is paused anyway."""
        if not self.settings.follow_window:
            self.rect = FULL
            return
        age = now - self._rect_t
        if age < 0.3:
            return
        loc = NSEvent.mouseLocation()
        mouse = (loc.x, loc.y)
        if not (self._rect_dirty or mouse != self._rect_mouse or (age > 2.0 and self.controller.v == 0.0)):
            return
        self._rect_t, self._rect_mouse, self._rect_dirty = now, mouse, False
        self.rect = self.page_rect(mouse)

    @objc.python_method
    def page_rect(self, mouse):
        """Screen-normalised (left, top, right, bottom) of the window under the pointer."""
        from AppKit import NSScreen

        primary_h = NSScreen.screens()[0].frame().size.height
        px, py = mouse[0], primary_h - mouse[1]  # Cocoa (y up) -> Quartz (y down)
        f = self.screen.frame()
        sx, sy, sw, sh = f.origin.x, primary_h - (f.origin.y + f.size.height), f.size.width, f.size.height
        try:
            windows = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID,
            )
        except Exception:
            return FULL
        me = os.getpid()
        for w in windows or ():
            if w.get("kCGWindowLayer", 0) != 0 or w.get("kCGWindowOwnerPID") == me:
                continue
            if w.get("kCGWindowAlpha", 1.0) < 0.05:
                continue
            b = w.get("kCGWindowBounds")
            if not b:
                continue
            x, y, ww, hh = b["X"], b["Y"], b["Width"], b["Height"]
            if not (x <= px < x + ww and y <= py < y + hh):
                continue
            left = min(max((x - sx) / sw, 0.0), 1.0)
            right = min(max((x + ww - sx) / sw, 0.0), 1.0)
            top = min(max((y - sy) / sh, 0.0), 1.0)
            bottom = min(max((y + hh - sy) / sh, 0.0), 1.0)
            if right - left < 0.2 or bottom - top < 0.2:
                return FULL  # mostly on another display, or tiny
            if bottom - top < MIN_PAGE:
                # Too short for gaze to resolve three zones: widen around its middle.
                mid = min(max((top + bottom) / 2, MIN_PAGE / 2), 1.0 - MIN_PAGE / 2)
                top, bottom = mid - MIN_PAGE / 2, mid + MIN_PAGE / 2
            return (left, top, right, bottom)
        return FULL

    # ------------------------------------------------------------ calibration
    @objc.python_method
    def start_calibration(self):
        if self.session is not None or not self.live():
            return
        if self.recentering:
            self.finishRecentre_(None)
        h = self.screen.frame().size.height
        try:
            notch = self.screen.safeAreaInsets().top
        except Exception:
            notch = 0.0
        self.session = cal.CalibrationSession(top=max(0.035, (notch + 20.0) / h))
        self.cal_phase = cal.INTRO
        self.cal_window, self.cal_view = ui.make_calibration_window(self.screen)
        self.cal_view.session = self.session
        self.cal_view.on_key = self.calibration_key
        self.cal_view.gaze = self.result_gaze
        NSApp.activateIgnoringOtherApps_(True)
        self.cal_window.makeKeyAndOrderFront_(None)
        self.cal_window.makeFirstResponder_(self.cal_view)
        # macOS does not always let a background app take keyboard focus, so
        # the calibration keys are also claimed system-wide while it is open.
        self.cal_keys = [
            self.hotkeys.register(name, 0, lambda code=code: self.calibration_key(code))
            for name, code in (("SPACE", ui.KEY_SPACE), ("RETURN", ui.KEY_RETURN), ("ESC", ui.KEY_ESC), ("R", ui.KEY_R))
        ]
        self.cal_timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1 / 60, self, "calTick:", None, True
        )
        NSRunLoop.mainRunLoop().addTimer_forMode_(self.cal_timer, NSRunLoopCommonModes)

    def calTick_(self, _timer):
        s = self.session
        if s is None:
            return
        s.tick(time.monotonic())
        if s.phase != self.cal_phase:
            self.cal_phase = s.phase
            if s.phase == cal.POINTS:
                NSCursor.hide()
            if s.phase in (cal.RESULT, cal.FAILED):
                NSCursor.unhide()
                self.save_recording(s)
            if s.phase == cal.RESULT:
                self.set_model(s.model)  # live preview; saved when accepted
                m = s.model
                log(
                    f"calibrated: {m.quality()}, vertical ±{m.cv_rmse[1] * 100:.1f}% / horizontal "
                    f"±{m.cv_rmse[0] * 100:.1f}% of the screen, {m.n_targets} points used"
                    + (f", {m.n_dropped} set aside as unreliable" if m.n_dropped else "")
                )
            elif s.phase == cal.FAILED:
                log("calibration failed:", s.error)
        self.cal_view.setNeedsDisplay_(True)

    @objc.python_method
    def save_recording(self, session):
        """Keep the raw recording: it is what you need to diagnose a bad calibration."""
        raw = getattr(session, "raw", None)
        if raw:
            try:
                config.APP_DIR.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(config.RECORDING_PATH, **raw)
            except OSError as exc:
                log("could not save the calibration recording:", exc)

    @objc.python_method
    def result_gaze(self):
        g = self.gaze
        if g is not None and g.valid and time.monotonic() - g.t < 0.5:
            return (g.x, g.y)
        return None

    @objc.python_method
    def calibration_key(self, code):
        s = self.session
        if s is None:
            return
        now = time.monotonic()
        go = code in (ui.KEY_SPACE, ui.KEY_RETURN)
        poor = s.phase == cal.RESULT and s.model.quality() == "Poor"
        if code == ui.KEY_ESC:
            self.end_calibration()  # on the result screen this accepts it as it is
        elif s.phase == cal.INTRO and go:
            s.begin(now)
        elif s.phase == cal.RESULT and go and not poor:
            self.end_calibration()
        elif s.phase in (cal.RESULT, cal.FAILED) and (code == ui.KEY_R or go):
            s.begin(now)

    @objc.python_method
    def end_calibration(self):
        if self.cal_timer is not None:
            self.cal_timer.invalidate()
        for handle in self.cal_keys:
            self.hotkeys.unregister(handle)
        self.cal_keys = []
        NSCursor.unhide()
        if self.cal_window is not None:
            self.cal_window.orderOut_(None)
        self.cal_window = self.cal_view = self.cal_timer = None
        session, self.session = self.session, None
        if session is not None and session.phase == cal.RESULT:
            session.model.save(config.MODEL_PATH)
        else:  # cancelled or failed: back to whatever was saved before
            self.set_model(GazeModel.load(config.MODEL_PATH))
        self.controller.reset()
        self._rect_dirty = True
        self.refresh_menu()
        self.request_access()

    # ------------------------------------------------------------- re-centre
    @objc.python_method
    def recenter(self):
        """One-point correction: look at the dot in the middle of the screen."""
        if self.model is None or self.session is not None or self.recentering or self.stopped:
            NSBeep()
            return
        with self.pipe_lock:
            self.recenter_samples = []
            self.recenter_t0 = time.monotonic()
            self.recentering = True
        self.overlay.show_centre(True)
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            1.8, self, "finishRecentre:", None, False
        )

    def finishRecentre_(self, _timer):
        if not self.recentering:
            return
        with self.pipe_lock:
            self.recentering = False
            samples = list(self.recenter_samples)
        self.overlay.show_centre(False)
        if len(samples) < 12:
            NSBeep()
            log("re-centre: could not see your eyes, nothing changed")
            return
        offset = np.clip(np.array([0.5, 0.5]) - np.median(np.stack(samples), axis=0), -0.4, 0.4)
        self.model.offset = offset
        self.model.save(config.MODEL_PATH)
        with self.pipe_lock:
            self.pipeline.reset()
        self.controller.reset()
        log(f"re-centred: shifted by {offset[0] * 100:+.0f}% across, {offset[1] * 100:+.0f}% down")


def log_to_file(path) -> None:
    """Send everything this process and its camera worker print to a file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 1_000_000:
            path.replace(path.with_name(path.stem + ".old.log"))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    except OSError:
        return
    from . import __version__

    log(f"---- eyescroll {__version__} started {time.strftime('%Y-%m-%d %H:%M:%S')} ----")


def run(camera: str = "auto", calibrate: bool = False) -> int:
    if config.AS_APP:
        log_to_file(config.LOG_PATH)  # opened from Finder there is no terminal to print to
    sys.setswitchinterval(0.001)  # hand the GIL to the scroll loop promptly
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    delegate = App.alloc().init()
    delegate.camera = camera
    delegate.force_calibration = calibrate
    app.setDelegate_(delegate)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.terminate_(None))
    app.run()
    return 0
