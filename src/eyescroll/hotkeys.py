"""System-wide hotkeys through Carbon's RegisterEventHotKey.

This is the one hotkey API on macOS that needs no privacy permission and
swallows the keystroke instead of also delivering it to the front app. The
handler runs on the main thread, from the application's event loop.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
from typing import Callable

CMD, SHIFT, OPTION, CONTROL = 0x100, 0x200, 0x800, 0x1000

# Virtual key codes (they name positions on the keyboard, not characters).
KEY = {
    "A": 0x00, "S": 0x01, "D": 0x02, "F": 0x03, "H": 0x04, "G": 0x05, "Z": 0x06, "X": 0x07, "C": 0x08,
    "V": 0x09, "B": 0x0B, "Q": 0x0C, "W": 0x0D, "E": 0x0E, "R": 0x0F, "Y": 0x10, "T": 0x11, "O": 0x1F,
    "U": 0x20, "I": 0x22, "P": 0x23, "L": 0x25, "J": 0x26, "K": 0x28, "N": 0x2D, "M": 0x2E,
    "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17, "9": 0x19, "7": 0x1A, "8": 0x1C,
    "0": 0x1D,
    "RETURN": 0x24, "TAB": 0x30, "SPACE": 0x31, "DELETE": 0x33, "ESC": 0x35,
    "LEFT": 0x7B, "RIGHT": 0x7C, "DOWN": 0x7D, "UP": 0x7E,
    "F1": 0x7A, "F2": 0x78, "F3": 0x63, "F4": 0x76, "F5": 0x60, "F6": 0x61, "F7": 0x62, "F8": 0x64,
    "F9": 0x65, "F10": 0x6D, "F11": 0x67, "F12": 0x6F, "F13": 0x69, "F14": 0x6B, "F15": 0x71,
    "F16": 0x6A, "F17": 0x40, "F18": 0x4F, "F19": 0x50, "F20": 0x5A,
}  # fmt: skip

_MODIFIER_NAMES = {
    "ctrl": CONTROL, "control": CONTROL, "⌃": CONTROL,
    "opt": OPTION, "option": OPTION, "alt": OPTION, "⌥": OPTION,
    "shift": SHIFT, "⇧": SHIFT,
    "cmd": CMD, "command": CMD, "⌘": CMD,
}  # fmt: skip
_KEY_ALIASES = {"ENTER": "RETURN", "ESCAPE": "ESC", "BACKSPACE": "DELETE"}
# In the order macOS writes them, with the matching NSEvent modifier flag.
_MODIFIER_GLYPHS = ((CONTROL, "⌃", 1 << 18), (OPTION, "⌥", 1 << 19), (SHIFT, "⇧", 1 << 17), (CMD, "⌘", 1 << 20))
_KEY_GLYPHS = {"RETURN": "↩", "TAB": "⇥", "SPACE": "Space", "DELETE": "⌫", "ESC": "⎋",
               "LEFT": "←", "RIGHT": "→", "DOWN": "↓", "UP": "↑"}  # fmt: skip
_MENU_CHARS = {"RETURN": "\r", "TAB": "\t", "SPACE": " ", "DELETE": "\x08", "ESC": "\x1b",
               "UP": "\uf700", "DOWN": "\uf701", "LEFT": "\uf702", "RIGHT": "\uf703"}  # fmt: skip


@dataclass(frozen=True)
class Combo:
    """A key with its modifiers, e.g. Option-Shift-S."""

    key: str  # a name in KEY
    modifiers: int

    @property
    def label(self) -> str:
        """The way macOS writes it: ⌥⇧S."""
        mods = "".join(glyph for bit, glyph, _ in _MODIFIER_GLYPHS if self.modifiers & bit)
        return mods + _KEY_GLYPHS.get(self.key, self.key)

    @property
    def menu_equivalent(self) -> tuple[str, int]:
        """(key equivalent, modifier mask) that make an NSMenuItem show this combination."""
        if self.key in _MENU_CHARS:
            char = _MENU_CHARS[self.key]
        elif self.key[0] == "F" and len(self.key) > 1:
            char = chr(0xF704 + int(self.key[1:]) - 1)
        else:
            char = self.key.lower()
        return char, sum(flag for bit, _, flag in _MODIFIER_GLYPHS if self.modifiers & bit)


def parse(spec: str) -> Combo:
    """'option+shift+s' (or 'alt-shift-s') -> Combo. Raises ValueError with a
    message fit to show the user."""
    parts = [p.strip() for p in spec.replace("-", "+").split("+") if p.strip()]
    if not parts:
        raise ValueError("no key given")
    key = parts[-1].upper()
    key = _KEY_ALIASES.get(key, key)
    if key not in KEY:
        raise ValueError(f"unknown key '{parts[-1]}'")
    modifiers = 0
    for name in parts[:-1]:
        if name.lower() not in _MODIFIER_NAMES:
            raise ValueError(f"unknown modifier '{name}'")
        modifiers |= _MODIFIER_NAMES[name.lower()]
    is_function_key = key[0] == "F" and len(key) > 1
    if not modifiers & (CONTROL | OPTION | CMD) and not is_function_key:
        # A system-wide hotkey swallows the keystroke: this one could never be typed again.
        raise ValueError(f"'{spec}' needs control, option or command")
    return Combo(key, modifiers)


_K_EVENT_CLASS_KEYBOARD = 0x6B657962  # 'keyb'
_K_EVENT_HOTKEY_PRESSED = 5
_K_EVENT_PARAM_DIRECT_OBJECT = 0x2D2D2D2D  # '----'
_TYPE_EVENT_HOTKEY_ID = 0x686B6964  # 'hkid'
_SIGNATURE = 0x45595343  # 'EYSC'


class _EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


class _EventHotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


_Handler = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)


class HotKeys:
    def __init__(self):
        self._carbon = c = ctypes.CDLL(ctypes.util.find_library("Carbon"))
        c.GetApplicationEventTarget.restype = ctypes.c_void_p
        c.InstallEventHandler.restype = ctypes.c_int32
        c.InstallEventHandler.argtypes = [
            ctypes.c_void_p,
            _Handler,
            ctypes.c_ulong,
            ctypes.POINTER(_EventTypeSpec),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        c.RegisterEventHotKey.restype = ctypes.c_int32
        c.RegisterEventHotKey.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            _EventHotKeyID,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        c.GetEventParameter.restype = ctypes.c_int32
        c.GetEventParameter.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        c.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        self._actions: dict[int, Callable[[], None]] = {}
        self._refs: dict[int, ctypes.c_void_p] = {}
        self._next = 1
        self._callback = _Handler(self._dispatch)  # must outlive the registration
        spec = _EventTypeSpec(_K_EVENT_CLASS_KEYBOARD, _K_EVENT_HOTKEY_PRESSED)
        self._target = c.GetApplicationEventTarget()
        status = c.InstallEventHandler(self._target, self._callback, 1, ctypes.byref(spec), None, None)
        if status != 0:
            raise OSError(f"InstallEventHandler failed ({status})")

    def register(self, key: str, modifiers: int, action: Callable[[], None]) -> int | None:
        """Returns a handle for unregister(), or None if the combination is
        already taken by something else."""
        ident = self._next
        ref = ctypes.c_void_p()
        status = self._carbon.RegisterEventHotKey(
            KEY[key], modifiers, _EventHotKeyID(_SIGNATURE, ident), self._target, 0, ctypes.byref(ref)
        )
        if status != 0:
            return None
        self._next += 1
        self._actions[ident] = action
        self._refs[ident] = ref
        return ident

    def unregister(self, ident: int | None) -> None:
        ref = self._refs.pop(ident, None)
        self._actions.pop(ident, None)
        if ref is not None:
            self._carbon.UnregisterEventHotKey(ref)

    def _dispatch(self, _call_ref, event, _user_data) -> int:
        hk = _EventHotKeyID()
        status = self._carbon.GetEventParameter(
            event,
            _K_EVENT_PARAM_DIRECT_OBJECT,
            _TYPE_EVENT_HOTKEY_ID,
            None,
            ctypes.sizeof(hk),
            None,
            ctypes.byref(hk),
        )
        if status == 0 and hk.signature == _SIGNATURE:
            action = self._actions.get(hk.id)
            if action:
                try:
                    action()
                except Exception:  # never let an exception cross into Carbon
                    import traceback

                    traceback.print_exc()
        return 0

    def unregister_all(self) -> None:
        for ident in list(self._refs):
            self.unregister(ident)
