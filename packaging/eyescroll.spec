# PyInstaller recipe for Eyescroll.app.   Build with:  scripts/build-app.sh
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

# MediaPipe is one large native library, loaded by path at run time, plus
# Python modules that import each other dynamically: take all of it.
mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    binaries=mp_binaries,
    datas=mp_datas + [(str(ROOT / "src/eyescroll/models/face_landmarker.task"), "eyescroll/models")],
    hiddenimports=mp_hidden,
    excludes=["tkinter", "pytest", "_pytest", "IPython", "PyInstaller"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="eyescroll",
    console=False,
    upx=False,
    target_arch="arm64",
    codesign_identity=None,  # ad-hoc; scripts/build-app.sh seals the finished bundle
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="eyescroll")
app = BUNDLE(
    coll,
    name="Eyescroll.app",
    icon=str(ROOT / "packaging" / "Eyescroll.icns"),
    bundle_identifier="com.kaikino.eyescroll",
    version=VERSION,
    info_plist={
        "CFBundleName": "Eyescroll",
        "CFBundleDisplayName": "Eyescroll",
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "LSUIElement": True,  # lives in the menu bar: no Dock icon, no app menu
        "LSMinimumSystemVersion": "15.0",  # set by the OpenCV build inside
        "LSApplicationCategoryType": "public.app-category.utilities",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": (
            "Eyescroll watches your eyes to tell whether you are looking at the top or the bottom of the page. "
            "The video is analysed on this Mac and is never saved or sent anywhere."
        ),
    },
)
