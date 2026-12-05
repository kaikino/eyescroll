"""Open Eyescroll when you log in, through the macOS login-items service.

Only Eyescroll.app can be a login item: a copy run from a terminal has no app
for macOS to open. macOS keeps the answer, and System Settings > General >
Login Items can change it at any time, so it is asked for when needed instead
of being remembered in settings.json.
"""

from __future__ import annotations

import sys

ENABLED = 1  # SMAppServiceStatusEnabled
NEEDS_APPROVAL = 2  # registered, but switched off by the user in System Settings


def service():
    """The login item for this app, or None when this is not Eyescroll.app."""
    if not getattr(sys, "frozen", False):
        return None
    try:
        from ServiceManagement import SMAppService

        return SMAppService.mainAppService()
    except Exception:
        return None


def available() -> bool:
    return service() is not None


def enabled(item=None) -> bool:
    item = item or service()
    return item is not None and item.status() == ENABLED


def set_enabled(on: bool, item=None) -> str:
    """Switch opening at login on or off. Returns '' if it worked, otherwise why not."""
    item = item or service()
    if item is None:
        return "only Eyescroll.app can open at login, not a copy run from a terminal"
    if on == enabled(item):
        return ""
    ok, error = item.registerAndReturnError_(None) if on else item.unregisterAndReturnError_(None)
    if not ok:
        return str(error.localizedDescription()) if error is not None else "macOS refused"
    if on and item.status() == NEEDS_APPROVAL:
        return "switched off in System Settings > General > Login Items: allow Eyescroll there"
    return ""


def open_settings() -> None:
    """Show the Login Items pane of System Settings."""
    try:
        from ServiceManagement import SMAppService

        SMAppService.openSystemSettingsLoginItems()
    except Exception:
        pass
