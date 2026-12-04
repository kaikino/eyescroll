"""Draw the app icon and write packaging/Eyescroll.icns.

    uv run python packaging/make_icon.py

The result is committed, so this only needs running to change the design.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from AppKit import (
    NSBezierPath,
    NSBitmapImageRep,
    NSColor,
    NSDeviceRGBColorSpace,
    NSGradient,
    NSGraphicsContext,
    NSMakePoint,
    NSMakeRect,
    NSPNGFileType,
    NSShadow,
)

SIZE = 1024
HERE = Path(__file__).parent


def rgb(hex_, alpha=1.0):
    r, g, b = (int(hex_[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, alpha)


def eye_outline(cx, cy, half_w, half_h):
    """An almond: two arcs meeting in a point at each corner."""
    p = NSBezierPath.bezierPath()
    left, right = NSMakePoint(cx - half_w, cy), NSMakePoint(cx + half_w, cy)
    k = half_w * 0.52
    p.moveToPoint_(left)
    p.curveToPoint_controlPoint1_controlPoint2_(right, NSMakePoint(cx - k, cy + half_h * 1.32), NSMakePoint(cx + k, cy + half_h * 1.32))
    p.curveToPoint_controlPoint1_controlPoint2_(left, NSMakePoint(cx + k, cy - half_h * 1.32), NSMakePoint(cx - k, cy - half_h * 1.32))
    p.closePath()
    return p


def chevron(cx, cy, half_w, rise):
    p = NSBezierPath.bezierPath()
    p.moveToPoint_(NSMakePoint(cx - half_w, cy))
    p.lineToPoint_(NSMakePoint(cx, cy + rise))
    p.lineToPoint_(NSMakePoint(cx + half_w, cy))
    p.setLineCapStyle_(1)  # round
    p.setLineJoinStyle_(1)
    return p


def draw() -> NSBitmapImageRep:
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, SIZE, SIZE, 8, 4, True, False, NSDeviceRGBColorSpace, 0, 0
    )
    ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(ctx)

    # The standard macOS icon plate: 824 pt rounded square on a 1024 pt canvas.
    plate_rect = NSMakeRect(100, 100, 824, 824)
    plate = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(plate_rect, 185, 185)
    NSGraphicsContext.saveGraphicsState()
    shadow = NSShadow.alloc().init()
    shadow.setShadowColor_(NSColor.colorWithWhite_alpha_(0.0, 0.32))
    shadow.setShadowOffset_((0, -12))
    shadow.setShadowBlurRadius_(24)
    shadow.set()
    rgb("123a8c").setFill()
    plate.fill()
    NSGraphicsContext.restoreGraphicsState()

    NSGraphicsContext.saveGraphicsState()
    plate.addClip()
    NSGradient.alloc().initWithColors_([rgb("0b1f5c"), rgb("1c5fd6"), rgb("5fb4ff")]).drawInRect_angle_(plate_rect, 90)
    # A soft sheen across the top, as if lit from above.
    sheen = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(-40, 560, 1104, 760))
    NSGradient.alloc().initWithColors_([NSColor.colorWithWhite_alpha_(1, 0.0), NSColor.colorWithWhite_alpha_(1, 0.20)]).drawInBezierPath_angle_(sheen, 90)
    NSGraphicsContext.restoreGraphicsState()

    cx, cy = 512, 512
    white = NSColor.whiteColor()

    # Which way the page will go: a mark above and below the eye.
    NSColor.colorWithWhite_alpha_(1, 0.62).setStroke()
    for y, rise in ((cy + 252, 62), (cy - 252, -62)):
        c = chevron(cx, y, 92, rise)
        c.setLineWidth_(40)
        c.stroke()

    outline = eye_outline(cx, cy, 300, 150)
    outline.setLineWidth_(46)
    outline.setLineJoinStyle_(1)
    white.setStroke()
    outline.stroke()

    white.setFill()
    NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - 104, cy - 104, 208, 208)).fill()
    rgb("0f2f85").setFill()
    NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - 52, cy - 52, 104, 104)).fill()
    white.setFill()
    NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx + 4, cy + 10, 34, 34)).fill()

    NSGraphicsContext.restoreGraphicsState()
    return rep


def main() -> int:
    rep = draw()
    master = HERE / "icon-1024.png"
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(str(master), True)
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "Eyescroll.iconset"
        iconset.mkdir()
        for points in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                px = points * scale
                name = f"icon_{points}x{points}{'@2x' if scale == 2 else ''}.png"
                subprocess.run(["sips", "-z", str(px), str(px), str(master), "--out", str(iconset / name)],
                               check=True, capture_output=True)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(HERE / "Eyescroll.icns")], check=True)
    print("wrote", HERE / "Eyescroll.icns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
