#!/bin/bash
# Publish the version in pyproject.toml: build the app, create the GitHub
# release with the .dmg attached, and point the Homebrew cask at it.
#
#   scripts/release.sh
#
# Expects a clean, pushed main branch and the tap checked out at
# ../homebrew-eyescroll (override with EYESCROLL_TAP=/path/to/tap).
set -euo pipefail
cd "$(dirname "$0")/.."

TAP=${EYESCROLL_TAP:-../homebrew-eyescroll}
CASK=$TAP/Casks/eyescroll.rb
VERSION=$(uv run python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
TAG=v$VERSION
DMG=dist/Eyescroll-$VERSION.dmg

[ -f "$CASK" ] || { echo "no cask at $CASK" >&2; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "uncommitted changes: commit them first, the release is built from this tree" >&2; exit 1; }
git fetch --quiet origin
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || { echo "HEAD is not what is on origin/main: push first" >&2; exit 1; }
if gh release view "$TAG" >/dev/null 2>&1; then
    echo "release $TAG already exists: raise the version in pyproject.toml and src/eyescroll/__init__.py" >&2
    exit 1
fi

uv run pytest -q
scripts/build-app.sh
SHA=$(shasum -a 256 "$DMG" | cut -d' ' -f1)

gh release create "$TAG" "$DMG" --title "Eyescroll $VERSION" --generate-notes

sed -i '' -E "s/^  version \".*\"/  version \"$VERSION\"/; s/^  sha256 \".*\"/  sha256 \"$SHA\"/" "$CASK"
git -C "$TAP" add Casks/eyescroll.rb
git -C "$TAP" commit --quiet -m "${RELEASE_MESSAGE:-eyescroll $VERSION}"
git -C "$TAP" push --quiet
echo "released $TAG; install with: brew install --cask kaikino/eyescroll/eyescroll"
