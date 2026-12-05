#!/bin/bash
# Build dist/Eyescroll.app and dist/Eyescroll-<version>.dmg (Apple Silicon).
#
#   scripts/build-app.sh
#
# The app is signed ad hoc: there is no Apple Developer ID behind it, so it is
# not notarised. The Homebrew cask takes care of that on install.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=$(uv run python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
APP=dist/Eyescroll.app
DMG=dist/Eyescroll-$VERSION.dmg

rm -rf build dist
uv run --group build pyinstaller packaging/eyescroll.spec --noconfirm --distpath dist --workpath build --log-level WARN
rm -rf dist/eyescroll  # the unbundled copy PyInstaller leaves beside the app

# One consistent signature over the finished bundle, then prove it holds.
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

# The frozen executable must at least start and know what it is.
GOT=$("$APP/Contents/MacOS/eyescroll" --version)
if [ "$GOT" != "$VERSION" ]; then
    echo "built app reports version '$GOT', expected '$VERSION'" >&2
    exit 1
fi

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp -Rc "$APP" "$STAGE/"  # -c: an APFS clone, takes no extra disk space
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "Eyescroll $VERSION" -srcfolder "$STAGE" -ov -format UDZO -quiet "$DMG"

echo "built $APP ($(du -sh "$APP" | cut -f1)) and $DMG ($(du -h "$DMG" | cut -f1))"
echo "sha256 $(shasum -a 256 "$DMG" | cut -d' ' -f1)"
