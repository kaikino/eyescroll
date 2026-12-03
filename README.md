# eyescroll

Scroll by looking. Look near the bottom of the page and it scrolls down; look
near the top and it scrolls up; look at the middle and it stays put. It works in
any app, on whatever window is under the mouse pointer.

It uses the MacBook's built-in camera. Everything runs on the Mac; no image is
stored or sent anywhere.

## Run it

```sh
cd ~/code/eyescroll
uv run eyescroll
```

An eye icon appears in the menu bar. The first start runs a 35-second
calibration: follow the dot with your eyes.

macOS asks for two permissions, both for the terminal app you start it from:

- **Camera** - asked on first start.
- **Accessibility** - needed to send scroll events. System Settings > Privacy &
  Security > Accessibility, switch on your terminal. eyescroll notices by itself.

`uv run eyescroll --doctor` checks both and tests the camera.

## Using it

| | |
|---|---|
| ⌃⌥⌘S | scrolling on / off |
| ⌃⌥⌘R | re-centre: look at the dot in the middle of the screen for a second |
| ⌃⌥⌘C | calibrate again |
| ⌃⌥⌘G | show where eyescroll thinks you are looking |

The same commands, plus speed and the size of the resting zone, are in the
menu-bar menu.

- The deeper into the top or bottom zone you look, the faster it goes. Just
  inside the zone it creeps, so while reading the page glides along at your pace.
- It holds off while you move the mouse, type or scroll by hand, and stops when
  you look away from the screen.
- If it starts drifting (you shifted in your chair), press ⌃⌥⌘R. If that is not
  enough, recalibrate with ⌃⌥⌘C.

Accuracy depends mostly on light: an evenly lit face and no bright window behind
you. Glasses work unless they reflect the screen strongly.

## How it works

```
camera 30 fps ──> tracker.py   (own process) MediaPipe face mesh + iris, 478 landmarks
                  features.py  14 numbers: iris and eyelid position, eye blendshapes, head pose
                  model.py     per-user ridge regression -> gaze point on the screen
                  gaze.py      blink veto, 3-frame median, One Euro filter
display 120 Hz ─> scroller.py  zones, dwell, critically damped velocity -> pixel scroll events
```

- **Accuracy.** A webcam cannot resolve gaze from the iris alone, so the model
  also uses the eyelids (the upper lid follows the eye down) and head pose, and
  it is fitted to you: 15 fixation points, then a few seconds of moving your head
  while looking at one point, which is what lets it tell head movement from eye
  movement. Regularisation is chosen by holding out whole calibration points,
  and that held-out error is the accuracy figure shown after calibration.
- **Fluidity.** Camera and inference run in a separate process, so the scroll
  loop is never stalled by them. Scroll events are posted once per display
  refresh, in whole pixels with the remainder carried over, and speed follows
  its target through a critically damped spring - no steps, no overshoot.

Settings and the calibration live in `~/Library/Application Support/eyescroll/`.

## Development

```sh
uv run pytest          # logic tests against a synthetic face; no camera needed
EYESCROLL_DEBUG=1 uv run eyescroll    # show the camera worker's full log
```
