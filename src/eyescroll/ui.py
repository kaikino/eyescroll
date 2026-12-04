"""AppKit windows: the calibration screen and the click-through overlay."""

from __future__ import annotations

import time

import objc
from AppKit import (
    NSBackingStoreBuffered,
    NSBezierPath,
    NSColor,
    NSFont,
    NSFontAttributeName,
    NSForegroundColorAttributeName,
    NSMakeRect,
    NSParagraphStyleAttributeName,
    NSMutableParagraphStyle,
    NSScreen,
    NSView,
    NSWindow,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
)
from Foundation import NSString
from Quartz import CALayer, CATransaction, CGColorCreateGenericRGB

from . import calibration as cal
from .hud import ACCENT, Glass, Spring

KEY_SPACE, KEY_RETURN, KEY_ESC, KEY_R = 49, 36, 53, 15
SCREEN_SAVER_LEVEL = 1000
OVERLAY_LEVEL = 26  # just above the menu bar and status items



def calibration_screen():
    """The screen the camera sits on: the built-in display if there is one."""
    import Quartz

    for screen in NSScreen.screens():
        number = screen.deviceDescription().get("NSScreenNumber")
        if number is not None and Quartz.CGDisplayIsBuiltin(int(number)):
            return screen
    return NSScreen.screens()[0]


def _text(s: str, size: float, colour, bold: bool = False, align: int = 1):
    style = NSMutableParagraphStyle.alloc().init()
    style.setAlignment_(align)  # 1 = centre
    font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
    attrs = {
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: colour,
        NSParagraphStyleAttributeName: style,
    }
    return NSString.stringWithString_(s), attrs


def _draw_centred(s: str, y: float, width: float, size: float, colour, bold: bool = False) -> None:
    string, attrs = _text(s, size, colour, bold)
    height = size * 1.4 * (s.count("\n") + 1)
    string.drawInRect_withAttributes_(NSMakeRect(40, y - height, width - 80, height), attrs)


class CalibrationView(NSView):
    """Draws whatever the CalibrationSession says to show. Flipped: y runs down."""

    def initWithFrame_(self, frame):
        self = objc.super(CalibrationView, self).initWithFrame_(frame)
        if self is not None:
            self.session = None
            self.on_key = None  # callable(key_code)
            self.gaze = None  # callable() -> (x, y) or None, for the result screen
        return self

    def isFlipped(self):
        return True

    def acceptsFirstResponder(self):
        return True

    def keyDown_(self, event):
        if self.on_key:
            self.on_key(event.keyCode())

    def mouseDown_(self, event):
        if self.on_key:
            self.on_key(KEY_SPACE)

    def drawRect_(self, rect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        NSColor.colorWithCalibratedWhite_alpha_(0.07, 1.0).set()
        NSBezierPath.fillRect_(b)
        s = self.session
        if s is None:
            return
        now = time.monotonic()
        white = NSColor.colorWithCalibratedWhite_alpha_(0.95, 1.0)
        dim = NSColor.colorWithCalibratedWhite_alpha_(0.62, 1.0)
        accent = NSColor.colorWithCalibratedRed_green_blue_alpha_(*ACCENT, 1.0)

        if s.phase == cal.INTRO:
            _draw_centred("Calibrate eye tracking", h * 0.30, w, 34, white, bold=True)
            _draw_centred(
                "Sit the way you normally read. A dot will move around the screen: follow it\n"
                "with your eyes and keep looking at it until it moves on.\n"
                "Stay relaxed - head still, eyes soft, blink when you need to.\n"
                "It takes about 40 seconds. Good, even light on your face helps a lot.",
                h * 0.30 + 150,
                w,
                17,
                dim,
            )
            if s.face_visible(now):
                _draw_centred("●  Face detected", h * 0.30 + 215, w, 16, NSColor.systemGreenColor())
            else:
                _draw_centred(
                    "●  No face detected - check the camera can see you", h * 0.30 + 215, w, 16, NSColor.systemOrangeColor()
                )
            _draw_centred("Press Space to start   ·   Esc to cancel", h * 0.30 + 290, w, 18, white)
            return

        if s.phase == cal.POINTS:
            # Thin progress bar along the very bottom, out of the way of the dots.
            accent.colorWithAlphaComponent_(0.55).set()
            NSBezierPath.fillRect_(NSMakeRect(0, h - 3, w * s.progress(now), 3))
            d = s.dot(now)
            if d:
                self._draw_dot(d[0] * w, d[1] * h, d[2], accent, white)
            return

        if s.phase == cal.RESULT and s.model is not None:
            m = s.model
            err = m.cv_rmse[1]
            colour = {
                "Excellent": NSColor.systemGreenColor(),
                "Good": NSColor.systemGreenColor(),
                "Fair": NSColor.systemYellowColor(),
                "Poor": NSColor.systemOrangeColor(),
            }[m.quality()]
            poor = m.quality() == "Poor"
            title = "Calibration was not reliable" if poor else "Calibration complete"
            _draw_centred(title, h * 0.30, w, 34, white, bold=True)
            _draw_centred(f"{m.quality()} - vertical accuracy about ±{err * 100:.0f}% of the screen height", h * 0.30 + 60, w, 20, colour)
            hint = "The ring shows where eyescroll thinks you are looking. Try the top and bottom of the screen."
            if m.quality() in ("Fair", "Poor"):
                hint += "\nFor a better result: more light on your face, no bright window behind you,\nand keep your eyes on each dot until it moves - relaxed, not staring."
            _draw_centred(hint, h * 0.30 + 145, w, 16, dim)
            keys = "Space: try again   ·   Esc: use it anyway" if poor else "Space: done   ·   R: redo"
            _draw_centred(keys, h * 0.30 + 225, w, 18, white)
            g = self.gaze() if self.gaze else None
            if g is not None:
                accent.colorWithAlphaComponent_(0.9).set()
                ring = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(g[0] * w - 22, g[1] * h - 22, 44, 44))
                ring.setLineWidth_(3)
                ring.stroke()
            return

        if s.phase == cal.FAILED:
            _draw_centred("Calibration did not work", h * 0.30, w, 34, white, bold=True)
            _draw_centred(s.error, h * 0.30 + 70, w, 18, NSColor.systemOrangeColor())
            _draw_centred("R: try again   ·   Esc: close", h * 0.30 + 140, w, 18, white)

    @objc.python_method
    def _draw_dot(self, x, y, ring, accent, white):
        # Shrinking ring = "hold still, recording"; small bright core = where to look.
        r = 9 + 17 * ring
        accent.colorWithAlphaComponent_(0.35).set()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(x - r, y - r, 2 * r, 2 * r)).fill()
        accent.set()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(x - 9, y - 9, 18, 18)).fill()
        white.set()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(x - 2.5, y - 2.5, 5, 5)).fill()


class KeyWindow(NSWindow):
    """Borderless windows refuse keyboard focus unless told otherwise."""

    def canBecomeKeyWindow(self):
        return True

    def canBecomeMainWindow(self):
        return True


def make_calibration_window(screen):
    frame = screen.frame()
    window = KeyWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        frame, NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False
    )
    window.setLevel_(SCREEN_SAVER_LEVEL)
    window.setOpaque_(True)
    window.setReleasedWhenClosed_(False)
    window.setCollectionBehavior_(
        NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
    )
    view = CalibrationView.alloc().initWithFrame_(NSMakeRect(0, 0, frame.size.width, frame.size.height))
    window.setContentView_(view)
    window.setFrame_display_(frame, True)
    return window, view


class Overlay:
    """A transparent, click-through window over the screen. It holds the gaze
    lens - a thin ring that rides where eyescroll thinks you are looking - and
    the glass target shown while re-centring.

    The lens is a ring rather than a bead of glass because glass blurs what is
    under it, and what is under it is the line you are reading."""

    LENS = 38.0
    TARGET = 34.0

    def __init__(self, screen):
        frame = screen.frame()
        self.w, self.h = frame.size.width, frame.size.height
        win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame, NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False
        )
        win.setLevel_(OVERLAY_LEVEL)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setIgnoresMouseEvents_(True)
        win.setHasShadow_(False)
        win.setReleasedWhenClosed_(False)
        win.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, self.w, self.h))
        view.setWantsLayer_(True)
        win.setContentView_(view)
        win.setFrame_display_(frame, True)
        self.window = win

        self.lens = CALayer.layer()
        self.lens.setBounds_(((0, 0), (self.LENS, self.LENS)))
        self.lens.setCornerRadius_(self.LENS / 2)
        self.lens.setBorderWidth_(2.0)
        self.lens.setBorderColor_(CGColorCreateGenericRGB(1, 1, 1, 0.92))
        self.lens.setShadowColor_(CGColorCreateGenericRGB(0, 0, 0, 1))  # keeps it visible on white pages
        self.lens.setShadowOpacity_(0.45)
        self.lens.setShadowRadius_(2.5)
        self.lens.setShadowOffset_((0, 0))
        self.lens.setOpacity_(0.0)
        view.layer().addSublayer_(self.lens)
        self.lens_on = False

        t = self.TARGET
        self.target = Glass(NSMakeRect((self.w - t) / 2, (self.h - t) / 2, t, t), t / 2)
        core = CALayer.layer()
        core.setFrame_((((t - 10) / 2, (t - 10) / 2), (10, 10)))
        core.setCornerRadius_(5)
        core.setBackgroundColor_(CGColorCreateGenericRGB(*ACCENT, 1.0))
        self.target.content.layer().addSublayer_(core)
        self.target.view.setHidden_(True)
        view.addSubview_(self.target.view)

        self.x = Spring(0.5, response=0.14)
        self.y = Spring(0.5, response=0.14)
        self.fade = Spring(0.0, response=0.25)
        win.orderFrontRegardless()

    def update(self, dt: float, gaze, show: bool) -> None:
        """Once per display frame. gaze: (x, y) screen-normalised, or None."""
        self.fade.target = 1.0 if show and gaze is not None else 0.0
        if self.fade.x < 0.01 and self.fade.target == 0.0:
            if self.lens_on:
                self.lens_on = False
                self._set(None, 0.0)
            self.fade.snap(0.0)
            return
        if gaze is not None:
            gx, gy = min(max(gaze[0], 0.0), 1.0), min(max(gaze[1], 0.0), 1.0)
            if not self.lens_on:  # appear in place rather than fly in
                self.x.snap(gx)
                self.y.snap(gy)
            self.x.target, self.y.target = gx, gy
        self.lens_on = True
        alpha = self.fade.step(dt)
        self._set((self.x.step(dt) * self.w, (1.0 - self.y.step(dt)) * self.h), min(max(alpha, 0.0), 1.0))

    def _set(self, position, opacity: float) -> None:
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        if position is not None:
            self.lens.setPosition_(position)
        self.lens.setOpacity_(opacity)
        CATransaction.commit()

    def show_centre(self, visible: bool) -> None:
        self.target.view.setHidden_(not visible)
