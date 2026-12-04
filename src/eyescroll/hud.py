"""The on-screen overlay, in Liquid Glass.

One element: a slim glass rail at the edge of the screen, in the resting zone
so that looking at it never scrolls anything.

* Its height stands for the page. A bead shows where your gaze is; the lighter
  stretch in the middle is the resting zone. When the bead leaves it the page
  moves, and the bead leans into the direction of travel.
* Hover and it opens into five buttons: on/off, re-centre, calibrate, speed,
  gaze lens. Point at one and a label beside the panel says what it does.
  Move away and it closes.
* Click the rail to switch scrolling on or off; drag it to put it elsewhere.

Everything that moves is driven by springs stepped once per display frame, so
motion can be interrupted and redirected mid-flight without a jump.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import objc
from AppKit import (
    NSBackingStoreBuffered,
    NSColor,
    NSAttributedString,
    NSEvent,
    NSFont,
    NSFontAttributeName,
    NSFontWeightMedium,
    NSFontWeightRegular,
    NSForegroundColorAttributeName,
    NSImage,
    NSImageSymbolConfiguration,
    NSImageView,
    NSMakeRect,
    NSMutableAttributedString,
    NSPanel,
    NSTextField,
    NSView,
    NSVisualEffectView,
    NSWindow,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
from Quartz import CALayer, CATransaction, CGColorCreateGenericRGB

ACCENT = (0.38, 0.78, 1.0)
AMBER = (1.0, 0.72, 0.25)
WINDOW_LEVEL = 25

# Geometry, in points.
THIN = 14.0  # rail width when closed
SHORT = 132.0  # rail height when closed
WIDE = 52.0
TALL = 188.0
MARGIN = 8.0  # gap to the screen edge
PAD = 13.0  # bead travel stops this far from the rail's ends
BUTTON = 30.0
GAP = 4.0


class Spring:
    """A damped spring toward `target`, integrated exactly for any time step.

    damping 1.0 never overshoots; a little less gives the slight settle that
    makes a shape change read as liquid rather than mechanical.
    """

    def __init__(self, value: float = 0.0, response: float = 0.3, damping: float = 1.0):
        self.x = self.target = value
        self.v = 0.0
        self.omega = 2.0 * math.pi / response
        self.zeta = damping

    def snap(self, value: float) -> None:
        self.x = self.target = value
        self.v = 0.0

    @property
    def resting(self) -> bool:
        return abs(self.x - self.target) < 1e-3 and abs(self.v) < 1e-2

    def step(self, dt: float) -> float:
        if self.resting:
            self.x, self.v = self.target, 0.0
            return self.x
        dt = min(max(dt, 0.0), 0.05)
        w, z = self.omega, self.zeta
        x0 = self.x - self.target
        if z >= 1.0:
            k = self.v + w * x0
            decay = math.exp(-w * dt)
            self.x = self.target + (x0 + k * dt) * decay
            self.v = (self.v - w * k * dt) * decay
        else:
            wd = w * math.sqrt(1.0 - z * z)
            b = (self.v + z * w * x0) / wd
            decay = math.exp(-z * w * dt)
            c, s = math.cos(wd * dt), math.sin(wd * dt)
            self.x = self.target + decay * (x0 * c + b * s)
            self.v = decay * ((b * wd - z * w * x0) * c - (x0 * wd + z * w * b) * s)
        return self.x


def _rgba(r, g, b, a):
    return CGColorCreateGenericRGB(r, g, b, a)


def _mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


class Glass:
    """A Liquid Glass surface (macOS 26), or a blurred one on older systems."""

    def __init__(self, frame, radius: float, clear: bool = False, tint=None):
        try:
            cls = objc.lookUpClass("NSGlassEffectView")
        except objc.nosuchclass_error:
            cls = None
        self.native = cls is not None
        if self.native:
            self.view = cls.alloc().initWithFrame_(frame)
            self.view.setStyle_(1 if clear else 0)  # NSGlassEffectViewStyleClear / Regular
            if tint is not None:
                self.view.setTintColor_(tint)
            self.content = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, frame.size.width, frame.size.height))
            self.view.setContentView_(self.content)
        else:
            self.view = NSVisualEffectView.alloc().initWithFrame_(frame)
            self.view.setMaterial_(13)  # HUD window
            self.view.setBlendingMode_(0)  # behind window
            self.view.setState_(1)  # always active
            self.view.setWantsLayer_(True)
            self.view.layer().setMasksToBounds_(True)
            self.content = self.view
        self.content.setWantsLayer_(True)
        self.set_radius(radius)

    def set_radius(self, radius: float) -> None:
        if self.native:
            self.view.setCornerRadius_(radius)
        else:
            self.view.layer().setCornerRadius_(radius)

    def set_frame(self, x: float, y: float, w: float, h: float) -> None:
        self.view.setFrame_(NSMakeRect(x, y, w, h))
        if self.native:
            self.content.setFrame_(NSMakeRect(0, 0, w, h))


class IconButton(NSView):
    """A symbol that lights up under the pointer and calls back when clicked."""

    def initWithSymbol_(self, symbol):
        self = objc.super(IconButton, self).initWithFrame_(NSMakeRect(0, 0, BUTTON, BUTTON))
        if self is None:
            return None
        self.action = None
        self.pressed = False
        self.lit = Spring(0.0, response=0.18)
        self.setWantsLayer_(True)
        self.back = CALayer.layer()
        self.back.setFrame_(((0, 0), (BUTTON, BUTTON)))
        self.back.setCornerRadius_(BUTTON / 2)
        self.back.setBackgroundColor_(_rgba(1, 1, 1, 1))
        self.back.setOpacity_(0.0)
        self.layer().addSublayer_(self.back)
        self.icon = NSImageView.alloc().initWithFrame_(NSMakeRect(0, 0, BUTTON, BUTTON))
        self.addSubview_(self.icon)
        self.symbol = None
        self.set_symbol(symbol)
        self.set_tint((1, 1, 1), 0.92)
        return self

    @objc.python_method
    def set_symbol(self, symbol: str) -> None:
        if symbol == self.symbol:
            return
        self.symbol = symbol
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
        if image is not None:
            config = NSImageSymbolConfiguration.configurationWithPointSize_weight_(14.0, NSFontWeightMedium)
            self.icon.setImage_(image.imageWithSymbolConfiguration_(config))

    @objc.python_method
    def set_tint(self, rgb, alpha: float = 1.0) -> None:
        self.icon.setContentTintColor_(NSColor.colorWithSRGBRed_green_blue_alpha_(*rgb, alpha))

    @objc.python_method
    def animate(self, dt: float, hovered: bool, pressed: bool) -> None:
        self.lit.target = 0.26 if pressed else (0.14 if hovered else 0.0)
        if not self.lit.resting:
            self.back.setOpacity_(max(self.lit.step(dt), 0.0))

    def acceptsFirstMouse_(self, _event):
        return True

    def hitTest_(self, point):
        # Take the click here rather than let the image view swallow it.
        return self if self.mouse_inRect_(point, self.frame()) and not self.isHidden() else None

    def mouseDown_(self, _event):
        self.pressed = True

    def mouseUp_(self, event):
        self.pressed = False
        inside = self.mouse_inRect_(self.convertPoint_fromView_(event.locationInWindow(), None), self.bounds())
        if inside and self.action:
            self.action()


class RailSurface(NSView):
    """The rail's own surface: click to switch on or off, drag to move."""

    def acceptsFirstMouse_(self, _event):
        return True

    def mouseDown_(self, _event):
        self.start = NSEvent.mouseLocation()
        self.origin = self.window().frame().origin
        self.dragging = False

    def mouseDragged_(self, _event):
        now = NSEvent.mouseLocation()
        dx, dy = now.x - self.start.x, now.y - self.start.y
        if not self.dragging and math.hypot(dx, dy) < 4.0:
            return
        self.dragging = True
        self.owner.dragged(self.origin.x + dx, self.origin.y + dy)

    def mouseUp_(self, _event):
        if getattr(self, "dragging", False):
            self.owner.dropped()
        else:
            self.owner.clicked()
        self.dragging = False


def _smoke():
    """Dark tint for the glass: white marks stay readable over any page."""
    return NSColor.colorWithSRGBRed_green_blue_alpha_(0.05, 0.06, 0.09, 0.42)


class Tip:
    """A glass label that slides out beside the panel to name what is under
    the pointer.

    The system's own tooltips are not used: they do not appear for a panel
    that never takes focus, in an app that is never frontmost."""

    HEIGHT = 26.0
    INSET = 12.0
    GAP = 8.0  # between the panel and the label

    def __init__(self):
        win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 10, self.HEIGHT), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False
        )
        win.setLevel_(WINDOW_LEVEL + 1)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setHasShadow_(False)
        win.setIgnoresMouseEvents_(True)
        win.setReleasedWhenClosed_(False)
        win.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        self.window = win
        self.glass = Glass(NSMakeRect(0, 0, 10, self.HEIGHT), self.HEIGHT / 2, tint=_smoke())
        win.contentView().addSubview_(self.glass.view)
        self.label = NSTextField.labelWithString_("")
        self.label.cell().setUsesSingleLineMode_(True)
        self.glass.content.addSubview_(self.label)
        self.fade = Spring(0.0, response=0.16)
        self.shown_for = None  # (text, hint, edge, y, side) currently laid out
        self.width = 10.0
        self.pending = None
        self.waited = 0.0

    @staticmethod
    def _styled(text: str, hint: str):
        out = NSMutableAttributedString.alloc().initWithString_attributes_(
            text,
            {
                NSFontAttributeName: NSFont.systemFontOfSize_weight_(12.0, NSFontWeightMedium),
                NSForegroundColorAttributeName: NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, 0.96),
            },
        )
        if hint:
            out.appendAttributedString_(
                NSAttributedString.alloc().initWithString_attributes_(
                    "   " + hint,
                    {
                        NSFontAttributeName: NSFont.systemFontOfSize_weight_(12.0, NSFontWeightRegular),
                        NSForegroundColorAttributeName: NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, 0.58),
                    },
                )
            )
        return out

    def point_at(self, dt: float, what) -> None:
        """what: (text, hint, panel_edge_x, centre_y, side) in screen points, or None.

        A label waits a moment before first appearing, so sweeping across the
        panel does not flicker; once one is up, moving to the next button
        swaps it at once."""
        if what is None:
            self.pending, self.waited = None, 0.0
            self.fade.target = 0.0
        else:
            if what != self.pending:
                self.pending, self.waited = what, 0.0
            self.waited += dt
            if self.fade.x > 0.5 or self.waited >= 0.12:
                self.fade.target = 1.0
                if what != self.shown_for:
                    self._lay_out(what)
        alpha = self.fade.step(dt)
        if alpha < 0.01 and self.fade.target == 0.0:
            if self.window.isVisible():
                self.window.orderOut_(None)
            self.shown_for = None
            return
        if self.shown_for is None:
            return
        _, _, edge, y, side = self.shown_for
        tuck = (1.0 - min(max(alpha, 0.0), 1.0)) * 7.0  # emerges from the panel
        x = edge - self.GAP - self.width + tuck if side == "right" else edge + self.GAP - tuck
        self.window.setFrameOrigin_((x, y - self.HEIGHT / 2))
        self.window.setAlphaValue_(min(max(alpha, 0.0), 1.0))
        if not self.window.isVisible():
            self.window.orderFrontRegardless()

    def _lay_out(self, what) -> None:
        self.shown_for = what
        self.label.setAttributedStringValue_(self._styled(what[0], what[1]))
        self.label.sizeToFit()  # the field knows its own padding; measuring the string alone clips the end
        size = self.label.frame().size
        self.width = math.ceil(size.width) + 2 * self.INSET
        self.label.setFrameOrigin_((self.INSET, (self.HEIGHT - size.height) / 2))
        self.window.setContentSize_((self.width, self.HEIGHT))
        self.glass.set_frame(0, 0, self.width, self.HEIGHT)


@dataclass
class HudState:
    enabled: bool = True  # eye scrolling switched on
    problem: str = ""  # why it cannot work right now ("" = fine)
    gaze: float | None = None  # gaze height on the page, 0 top .. 1 bottom
    speed: float = 0.0  # scroll velocity as a fraction of full speed, + = down
    paused: bool = False  # holding off for the mouse or keyboard
    dead: tuple[float, float] = (0.3, 0.7)
    speed_name: str = "Medium"
    lens: bool = False


SPEED_SYMBOL = {
    "Slow": "gauge.with.dots.needle.33percent",
    "Medium": "gauge.with.dots.needle.50percent",
    "Fast": "gauge.with.dots.needle.67percent",
}


class GlassRail:
    def __init__(
        self, screen, side: str = "right", y: float = 0.5, actions: dict | None = None, on_moved=None, keys=None
    ):
        self.keys = keys or {}  # button name -> its shortcut, as text
        self.screen = screen
        self.side = side if side in ("left", "right") else "right"
        self.y = min(max(y, 0.12), 0.88)
        self.actions = actions or {}
        self.on_moved = on_moved
        self.win_w, self.win_h = WIDE + MARGIN + 12.0, TALL + 12.0

        win = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, self.win_w, self.win_h),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setHasShadow_(False)
        win.setHidesOnDeactivate_(False)
        win.setFloatingPanel_(True)
        win.setLevel_(WINDOW_LEVEL)  # after setFloatingPanel_, which resets the level
        win.setBecomesKeyOnlyIfNeeded_(True)
        win.setReleasedWhenClosed_(False)
        win.setIgnoresMouseEvents_(True)  # switched on only while the pointer is over the glass
        win.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        root = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, self.win_w, self.win_h))
        win.setContentView_(root)
        self.window = win

        self.glass = Glass(NSMakeRect(0, 0, THIN, SHORT), THIN / 2, tint=_smoke())
        self.tip = Tip()
        root.addSubview_(self.glass.view)
        self.surface = RailSurface.alloc().initWithFrame_(NSMakeRect(0, 0, THIN, SHORT))
        self.surface.owner = self
        self.surface.setWantsLayer_(True)
        self.surface.setAutoresizingMask_(18)  # width + height
        self.glass.content.addSubview_(self.surface)

        layer = self.surface.layer()
        self.rest = CALayer.layer()  # the resting zone
        self.rest.setCornerRadius_(1.5)
        self.rest.setBackgroundColor_(_rgba(1, 1, 1, 1))
        layer.addSublayer_(self.rest)
        self.bead = CALayer.layer()
        self.bead.setShadowOffset_((0, 0))
        self.bead.setShadowRadius_(5.0)
        layer.addSublayer_(self.bead)

        self.buttons: dict[str, IconButton] = {}
        for name, symbol in (
            ("power", "power"),
            ("recentre", "scope"),
            ("calibrate", "dot.viewfinder"),
            ("speed", SPEED_SYMBOL["Medium"]),
            ("lens", "eye"),
        ):
            b = IconButton.alloc().initWithSymbol_(symbol)
            b.action = self.actions.get(name)
            b.setHidden_(True)
            self.glass.content.addSubview_(b)
            self.buttons[name] = b

        self.open = Spring(0.0, response=0.34, damping=0.78)  # 0 rail .. 1 panel
        self.shown = Spring(0.0, response=0.30)  # 0 hidden .. 1 visible
        self.pos = Spring(0.5, response=0.16)  # bead position along the rail
        self.lean = Spring(0.0, response=0.22)  # bead stretch, signed
        self.life = Spring(0.0, response=0.25)  # bead opacity
        self.away_for = 0.0
        self.pointer_in = False
        self.dragging = False
        self.clock = 0.0
        self._layout = None
        self._paint = None
        self._place()

    # ------------------------------------------------------------- placement
    def _place(self) -> None:
        f = self.screen.frame()
        x = f.origin.x + f.size.width - self.win_w if self.side == "right" else f.origin.x
        y = f.origin.y + f.size.height * (1.0 - self.y) - self.win_h / 2
        self.window.setFrameOrigin_((x, y))
        self._layout = None

    def dragged(self, x: float, y: float) -> None:
        f = self.screen.frame()
        x = min(max(x, f.origin.x), f.origin.x + f.size.width - self.win_w)
        y = min(max(y, f.origin.y + 20), f.origin.y + f.size.height - self.win_h - 30)
        self.dragging = True
        self.window.setFrameOrigin_((x, y))

    def dropped(self) -> None:
        """Snap to the nearer side edge and remember the spot."""
        self.dragging = False
        f, w = self.screen.frame(), self.window.frame()
        self.side = "right" if w.origin.x + self.win_w / 2 > f.origin.x + f.size.width / 2 else "left"
        centre = w.origin.y + self.win_h / 2
        self.y = min(max(1.0 - (centre - f.origin.y) / f.size.height, 0.12), 0.88)
        self._place()
        if self.on_moved:
            self.on_moved(self.side, self.y)

    def clicked(self) -> None:
        action = self.actions.get("power")
        if action:
            action()

    # ------------------------------------------------------------ visibility
    def set_visible(self, visible: bool, animate: bool = True) -> None:
        self.shown.target = 1.0 if visible else 0.0
        if not animate:
            self.shown.snap(self.shown.target)
        if visible:
            self.window.orderFrontRegardless()

    # ---------------------------------------------------------------- frames
    def _glass_rect(self, opening: float, shown: float) -> tuple[float, float, float, float]:
        w = THIN + (WIDE - THIN) * opening
        h = SHORT + (TALL - SHORT) * opening
        slide = (1.0 - shown) * 14.0  # tucks toward the edge while hiding
        x = self.win_w - MARGIN - w + slide if self.side == "right" else MARGIN - slide
        return x, (self.win_h - h) / 2, w, h

    def update(self, dt: float, state: HudState) -> None:
        """Once per display frame."""
        self.clock += dt
        shown = self.shown.step(dt)
        if shown < 0.01 and self.shown.target == 0.0:
            if self.window.isVisible():
                self.window.orderOut_(None)
            self.tip.point_at(dt, None)
            return

        # Pointer: open while it is over the glass, close a moment after it leaves.
        gx, gy, gw, gh = self._glass_rect(max(self.open.x, 0.0), shown)
        origin = self.window.frame().origin
        mouse = NSEvent.mouseLocation()
        mx, my = mouse.x - origin.x, mouse.y - origin.y
        inside = gx - 4 <= mx <= gx + gw + 4 and gy - 4 <= my <= gy + gh + 4
        if inside != self.pointer_in:
            self.pointer_in = inside
            self.window.setIgnoresMouseEvents_(not inside)
        self.away_for = 0.0 if inside or self.dragging else self.away_for + dt
        self.open.target = 1.0 if (inside and not self.dragging) or (self.open.target == 1.0 and self.away_for < 0.35) else 0.0
        opening = self.open.step(dt)

        gx, gy, gw, gh = self._glass_rect(opening, shown)
        layout = (round(gx, 2), round(gw, 2), round(gh, 2), self.side, round(shown, 3))
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        if layout != self._layout:
            self._layout = layout
            self.window.setAlphaValue_(min(max(shown, 0.0), 1.0))
            self.glass.set_frame(gx, gy, gw, gh)
            self.glass.set_radius(min(THIN / 2 + (17.0 - THIN / 2) * max(opening, 0.0), gw / 2))
            self._lay_out_buttons(gw, gh, opening)

        track_x = gw - THIN / 2 if self.side == "right" else THIN / 2
        self._draw_track(dt, state, track_x, gh)
        over = self._update_buttons(dt, state, mx - gx, my - gy, opening)
        CATransaction.commit()
        self.tip.point_at(dt, self._label(over, state, origin, gx, gy, gw, gh, opening))

    def describe(self, name: str, s: HudState) -> tuple[str, str]:
        """What a button does, and its shortcut or how to use it."""
        key = self.keys.get(name, "")
        if name == "power":
            return ("Turn eye scrolling off" if s.enabled else "Turn eye scrolling on", key)
        if name == "recentre":
            return ("Re-centre if it drifts: look at the dot", key)
        if name == "calibrate":
            return ("Recalibrate, about 40 seconds", key)
        if name == "speed":
            return (f"Speed: {s.speed_name}", "click to change")
        if name == "lens":
            return ("Hide the gaze ring", "") if s.lens else ("Show a ring where you are looking", "")
        return ("", "")

    def _label(self, over, s: HudState, origin, gx, gy, gw, gh, opening):
        """The label to show right now, with where to put it, or None."""
        if not self.pointer_in or self.dragging or opening < 0.9:
            return None
        edge = origin.x + gx if self.side == "right" else origin.x + gx + gw  # the panel's inner edge
        if over is not None:
            text, hint = self.describe(over, s)
            f = self.buttons[over].frame()
            return (text, hint, round(edge), round(origin.y + gy + f.origin.y + BUTTON / 2), self.side)
        if s.problem:  # pointing at the rail itself while the amber dot is showing
            return (s.problem, "", round(edge), round(origin.y + gy + gh / 2), self.side)
        return None

    def _lay_out_buttons(self, gw: float, gh: float, opening: float) -> None:
        alpha = min(max((opening - 0.45) / 0.5, 0.0), 1.0)
        free = gw - THIN  # the part of the panel beside the track
        x = (free - BUTTON) / 2 + (2.0 if self.side == "right" else THIN - 2.0)
        n = len(self.buttons)
        total = n * BUTTON + (n - 1) * GAP
        top = (gh + total) / 2 - BUTTON
        for i, b in enumerate(self.buttons.values()):
            b.setHidden_(alpha < 0.02)
            b.setAlphaValue_(alpha)
            b.setFrameOrigin_((x, top - i * (BUTTON + GAP)))

    def _draw_track(self, dt: float, s: HudState, x: float, gh: float) -> None:
        span = gh - 2 * PAD
        at = lambda frac: gh - PAD - span * min(max(frac, 0.0), 1.0)  # noqa: E731  (page top = rail top)

        working = s.enabled and not s.problem
        seen = working and s.gaze is not None
        if seen:
            self.pos.target = s.gaze
        self.lean.target = s.speed if seen else 0.0
        self.life.target = (0.45 if s.paused else 1.0) if seen else 0.0
        pos, lean, life = self.pos.step(dt), self.lean.step(dt), self.life.step(dt)

        top, bottom = at(s.dead[0]), at(s.dead[1])
        self.rest.setFrame_(((x - 1.5, bottom), (3.0, top - bottom)))
        self.rest.setOpacity_(0.30 if working else 0.14)

        if s.problem:
            # Nothing to track: a slow amber pulse says "needs attention".
            pulse = 0.55 + 0.35 * math.sin(self.clock * 2.6)
            self.bead.setFrame_(((x - 3.5, gh / 2 - 3.5), (7.0, 7.0)))
            self.bead.setCornerRadius_(3.5)
            self.bead.setBackgroundColor_(_rgba(*AMBER, 1.0))
            self.bead.setShadowColor_(_rgba(*AMBER, 1.0))
            self.bead.setShadowOpacity_(0.8)
            self.bead.setOpacity_(pulse)
            return

        amount = min(abs(lean), 1.0) ** 0.6
        stretch = 15.0 * amount
        height = 7.0 + stretch
        centre = at(pos) - math.copysign(stretch / 2, lean)  # leans toward where the page is going
        centre = min(max(centre, PAD - 4 + height / 2), gh - PAD + 4 - height / 2)
        colour = _mix((1.0, 1.0, 1.0), ACCENT, min(amount * 1.6, 1.0))
        self.bead.setFrame_(((x - 3.5, centre - height / 2), (7.0, height)))
        self.bead.setCornerRadius_(3.5)
        self.bead.setBackgroundColor_(_rgba(*colour, 1.0))
        self.bead.setShadowColor_(_rgba(*ACCENT, 1.0))
        self.bead.setShadowOpacity_(min(amount * 1.4, 0.9))
        self.bead.setOpacity_(max(life, 0.0))

    def _update_buttons(self, dt: float, s: HudState, mx: float, my: float, opening: float) -> str | None:
        """Repaint and animate the buttons; returns the one under the pointer."""
        if opening < 0.3:
            return None
        paint = (s.enabled, s.speed_name, s.lens)
        if paint != self._paint:
            self._paint = paint
            b = self.buttons
            b["power"].set_tint(ACCENT if s.enabled else (1, 1, 1), 1.0 if s.enabled else 0.55)
            b["speed"].set_symbol(SPEED_SYMBOL.get(s.speed_name, SPEED_SYMBOL["Medium"]))
            b["lens"].set_symbol("eye" if s.lens else "eye.slash")
            b["lens"].set_tint((1, 1, 1), 0.92 if s.lens else 0.55)
        hovered = None
        for name, b in self.buttons.items():
            f = b.frame()
            over = f.origin.x <= mx <= f.origin.x + BUTTON and f.origin.y <= my <= f.origin.y + BUTTON
            over = over and self.pointer_in
            b.animate(dt, over, b.pressed)
            if over:
                hovered = name
        return hovered
