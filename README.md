# eyescroll

Scroll by looking. Look near the bottom of the page and it scrolls down; look
near the top and it scrolls up; look at the middle and it stays put. It works in
any app, on whatever window is under the mouse pointer.

It uses the MacBook's built-in camera. Everything runs on the Mac; no image is
stored or sent anywhere.

https://github.com/user-attachments/assets/ed033ae6-5e44-4137-b98c-c6758bc969ce

Reading a PDF in Preview without touching the mouse or keyboard. The faint ring
is where Eyescroll thinks the eyes are (the optional gaze lens), and the rail at
the right edge shows the gaze height.

## Install

Needs a Mac with Apple silicon and macOS 15 or later.

```sh
brew install --cask kaikino/eyescroll/eyescroll
xattr -dr com.apple.quarantine /Applications/Eyescroll.app
```

The second line is needed because the app is not notarised by Apple (that
takes a paid developer account): without it macOS refuses to open the
download. Or download the `.dmg` from
[Releases](https://github.com/kaikino/eyescroll/releases), drag Eyescroll to
Applications and run the same `xattr` line.

Open Eyescroll like any app. It has no window and no Dock icon: an eye appears
in the menu bar and a slim glass rail at the edge of the screen. The first
start goes in three steps:

- **Camera** - macOS asks straight away.
- **Calibration** - 40 seconds of following a dot with your eyes.
- **Accessibility** - asked last; it is what lets Eyescroll send scroll
  events. Switch Eyescroll on in System Settings > Privacy &
  Security > Accessibility. It notices by itself, and until then nothing
  scrolls and the menu says so. After an update macOS wants this switched off
  and on again, because the app is not signed with a developer certificate.

To have it start with the Mac, choose **Open at login** in the menu-bar eye's
menu (or run `/Applications/Eyescroll.app/Contents/MacOS/eyescroll
--open-at-login on`). macOS lists it under System Settings > General > Login
Items, where it can be removed again. If something does not work, the menu-bar
eye says why, and `~/Library/Logs/eyescroll.log` has the details.

Remove it with `brew uninstall --cask eyescroll` (add `--zap` to delete the
calibration and settings too).

## Run from source

```sh
git clone https://github.com/kaikino/eyescroll.git
cd eyescroll
uv run eyescroll
```

Started this way, the two permissions belong to the terminal app you run it
from (the app itself, e.g. cmux - not whatever `$TERM_PROGRAM` says), and
messages are printed there. `uv run eyescroll --doctor` checks both
permissions and tests the camera.

## Using it

The overlay is a slim glass rail at the edge of the screen (Liquid Glass on
macOS 26, a blurred panel on older systems).

- Its height stands for the page. The bead is your gaze; the lighter stretch in
  the middle is the resting zone. When the bead leaves it, the page moves and
  the bead leans the way it is going.
- Hover over it and it opens into five buttons: on/off, re-centre, calibrate,
  speed, gaze lens. Point at a button and a label beside the panel says what
  it does and gives its shortcut. Click the rail itself to switch scrolling on
  or off; drag it to move it.
- An amber dot means it cannot work right now; point at the rail for the reason.

| | |
|---|---|
| ⌥⇧S | scrolling on / off |
| ⌥⇧R | re-centre: look at the dot in the middle of the screen for a second |
| ⌥⇧C | calibrate again |
| ⌥⇧G | show / hide the overlay |
| ⌥⇧E | stop Eyescroll altogether, or start it again |

Option-Shift plus a letter: thumb and little finger of the left hand, and it
stays clear of the window managers (Option, Control-Option) and of app
shortcuts (Command). The menu-bar eye has the same commands plus the less-used
settings.

To change a shortcut, edit `keys` in
`~/Library/Application Support/eyescroll/settings.json` and restart:

```json
"keys": { "toggle": "option+shift+s", "recentre": "ctrl+option+r", "calibrate": "f6", "overlay": "", "stop": "option+shift+e" }
```

Modifiers are `ctrl`, `option`, `shift`, `cmd`; keys are letters, digits,
`f1`-`f20`, `space`, `return`, `tab`, `esc`, `delete` and the arrows. An empty
string switches that shortcut off.

- The deeper into the top or bottom zone you look, the faster it goes. Just
  inside the zone it creeps, so while reading the page glides along at your pace.
- It holds off while you move the mouse, type or scroll by hand, and stops when
  you look away from the screen. The camera switches off while the screen is
  locked or asleep.
- It pauses when your face leaves the camera's view, and also when the face is
  only partly in the picture (chin or forehead cut off by the edge, about a
  sixth of the face or more): the eyes cannot be read reliably then. The amber
  dot on the rail and the menu say so. It carries on half a second after your
  whole face is back. If it pauses while you are sitting normally, tilt the
  screen until your whole face is in view; `eyescroll --doctor` reports how
  much of it the camera sees.
- If it starts drifting (you shifted in your chair), press ⌥⇧R. If that is not
  enough, recalibrate with ⌥⇧C.
- ⌥⇧E stops everything short of quitting: the camera goes off, the overlay
  leaves the screen and only the menu-bar eye stays. Press it again, or open
  Eyescroll again, to carry on where you were.

Accuracy depends mostly on light: an evenly lit face and no bright window behind
you. Glasses work unless they reflect the screen strongly.

## How it works

```
camera 30 fps ──> tracker.py   (own process) MediaPipe face mesh + iris, 478 landmarks
                  features.py  iris and eyelid position, eye blendshapes, head pose
                  model.py     per-user ridge regression -> gaze point on the screen
                  gaze.py      blink veto, 3-frame median, One Euro filter
display 120 Hz ─> scroller.py  zones, dwell, critically damped velocity -> pixel scroll events
                  hud.py       the glass overlay, animated by springs on the same clock
```

- **Accuracy.** A webcam cannot resolve gaze from the iris alone, so the model
  also reads the eyelids (the upper lid follows the eye down), and it is fitted
  to you from 21 fixation points. What limits accuracy is how repeatably your
  eyes sit for the same spot - about a tenth of the screen height - so the
  model is kept deliberately small (five eye features for vertical, two for
  horizontal, one fixed term for head pitch), the opening seconds of a
  calibration are discarded, and points the rest disagree with are set aside.
  The accuracy shown after calibration is the error on points the model was
  not fitted to.
- **Fluidity.** Camera and inference run in a separate process, so the scroll
  loop is never stalled by them. Scroll events are posted once per display
  refresh, in whole pixels with the remainder carried over, and speed follows
  its target through a critically damped spring - no steps, no overshoot.

Settings and the calibration live in `~/Library/Application Support/eyescroll/`.

## Development

```sh
uv run pytest          # logic tests against a synthetic face; no camera needed
EYESCROLL_DEBUG=1 uv run eyescroll    # show the camera worker's full log
EYESCROLL_HOME=/tmp/es uv run eyescroll   # separate settings and calibration
scripts/build-app.sh   # dist/Eyescroll.app and dist/Eyescroll-<version>.dmg
scripts/release.sh     # build, publish a GitHub release, update the Homebrew cask
```

The app is built with PyInstaller (`packaging/eyescroll.spec`). Inside the
bundle the executable also serves as the camera worker: it starts itself again
with `--tracker`. To release, raise `version` in `pyproject.toml` and
`__version__` in `src/eyescroll/__init__.py`, commit, and run
`scripts/release.sh`; it expects the tap checked out next to this repository
as `../homebrew-eyescroll`.

Eyescroll bundles [MediaPipe](https://github.com/google-ai-edge/mediapipe) and
its face landmark model, [OpenCV](https://opencv.org), NumPy and PyObjC.
