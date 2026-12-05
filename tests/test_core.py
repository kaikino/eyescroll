import numpy as np
import pytest

from eyescroll import features as ft
from eyescroll.gaze import BLINK, EDGE, NO_FACE, GazeParams, GazePipeline, OneEuro
from eyescroll.model import CalibrationError, GazeModel, clean_fixation, fit
from eyescroll.scroller import ScrollController, ScrollParams

from sim import GRID, FakeFace, calibration_set


@pytest.fixture(scope="module")
def model():
    x, y, g = calibration_set(FakeFace(1), GRID)
    return fit(x, y, g)


def test_record_roundtrip():
    vals = np.arange(ft.N_FEATURES + ft.N_AUX, dtype=np.float32)
    flags, tc, td, out = ft.unpack_record(ft.pack_record(ft.FLAG_FACE, 1.5, 1.6, vals))
    assert (flags, tc, td) == (ft.FLAG_FACE, 1.5, 1.6)
    assert np.array_equal(out, vals)
    with pytest.raises(ValueError):
        ft.unpack_record(b"\0" * ft.RECORD_SIZE)


def test_extract_geometry():
    """Moving only the iris landmarks down must raise iris_y and nothing else."""
    rng = np.random.default_rng(0)
    lm = rng.uniform(0.3, 0.7, size=(ft.NUM_LANDMARKS, 2))
    lm[ft.R_OUTER], lm[ft.R_INNER] = (0.40, 0.50), (0.46, 0.50)
    lm[ft.L_INNER], lm[ft.L_OUTER] = (0.54, 0.50), (0.60, 0.50)
    for idx, cx in ((ft.R_IRIS, 0.43), (ft.L_IRIS, 0.57)):
        lm[list(idx)] = (cx, 0.50)
    a = ft.extract(lm, {}, np.eye(4), 1920, 1080)
    lm2 = lm.copy()
    for idx in (ft.R_IRIS, ft.L_IRIS):
        lm2[list(idx), 1] += 0.01
    b = ft.extract(lm2, {}, np.eye(4), 1920, 1080)
    assert a[ft.F["iris_y"]] == pytest.approx(0.0, abs=1e-6)
    assert b[ft.F["iris_y"]] == pytest.approx(0.01 * 1080 / (0.20 * 1920), rel=1e-4)
    assert b[ft.F["iris_x"]] == pytest.approx(a[ft.F["iris_x"]], abs=1e-6)
    assert b[ft.F["lid_up"]] == pytest.approx(a[ft.F["lid_up"]], abs=1e-6)
    # A rolled head must not leak iris_x into iris_y: rotate everything 20 degrees.
    c, s = np.cos(0.35), np.sin(0.35)
    px = (lm2 - 0.5) * (1920, 1080)
    rot = px @ np.array([[c, s], [-s, c]]) / (1920, 1080) + 0.5
    r = ft.extract(rot, {}, np.eye(4), 1920, 1080)
    assert r[ft.F["iris_y"]] == pytest.approx(b[ft.F["iris_y"]], rel=1e-3)


def test_extract_measures_how_much_of_the_face_is_in_the_picture():
    rng = np.random.default_rng(1)
    lm = rng.uniform(0.3, 0.7, size=(ft.NUM_LANDMARKS, 2))
    lm[ft.R_OUTER], lm[ft.L_OUTER] = (0.40, 0.50), (0.60, 0.50)  # eyes 200 px apart in a 1000 px picture
    i, r = ft.N_FEATURES + ft.A["in_frame"], ft.N_FEATURES + ft.A["eye_room"]
    a = ft.extract(lm, {}, np.eye(4), 1000, 1000)
    eyes = lm[list(ft.EYE_POINTS)]
    assert a[i] == 1.0
    assert a[r] == pytest.approx(min(eyes.min(), 1 - eyes.max()) / 0.2, rel=1e-4)
    low = lm + (0, 0.45)  # sink in the chair: the lower face slides out of the bottom of the picture
    b = ft.extract(low, {}, np.eye(4), 1000, 1000)
    assert b[i] == pytest.approx(np.mean(low[:, 1] <= 1.0)) and 0.2 < b[i] < 0.9
    assert b[r] < 0  # some eye points are past the edge


def test_fit_recovers_gaze(model):
    assert model.cv_rmse[1] < 0.07, model.cv_rmse
    face = FakeFace(7)
    errs = []
    for gy in np.linspace(0.0, 1.0, 21):
        pred = np.mean([model.predict(face.frame(0.5, gy)) for _ in range(30)], axis=0)
        errs.append(pred[1] - gy)
    assert np.max(np.abs(errs)) < 0.07, errs


def test_fit_uses_only_eye_features(model):
    from eyescroll.model import X_FEATURES, Y_FEATURES

    for dim, used in ((0, X_FEATURES), (1, Y_FEATURES)):
        nonzero = {ft.FEATURES[i] for i in np.nonzero(model.w[dim])[0]}
        assert nonzero <= set(used) and nonzero


def test_fit_extrapolates_past_the_screen(model):
    face = FakeFace(8)
    below = np.mean([model.predict(face.frame(0.5, 1.5))[1] for _ in range(30)])
    above = np.mean([model.predict(face.frame(0.5, -0.4))[1] for _ in range(30)])
    assert below > 1.2 and above < -0.25  # compressed (features saturate) but clearly off-screen


def test_head_movement_is_compensated(model):
    """Nodding while fixating the centre must not read as looking up or down."""
    face = FakeFace(9)
    for pitch in (-0.05, 0.05):
        pred = np.mean([model.predict(face.frame(0.5, 0.5, head=(pitch, 0, 0)))[1] for _ in range(40)])
        assert abs(pred - 0.5) < 0.06, (pitch, pred)  # ~0.11 off without the pitch term


def test_turning_or_leaning_does_not_blow_up(model):
    """Features the model was never shown variation in must not move the estimate."""
    face = FakeFace(10)
    for head in ((0.0, 0.3, 0.0), (0.0, -0.3, 0.0), (0.0, 0.0, 0.25)):
        pred = np.mean([model.predict(face.frame(0.5, 0.5, head=head))[1] for _ in range(40)])
        assert abs(pred - 0.5) < 0.05, (head, pred)


def test_fit_sets_aside_targets_that_were_not_looked_at():
    """Two fixations 0.3 of the screen away from their dot: found and dropped."""
    face = FakeFace(3)
    x, y, g = calibration_set(face, GRID, wobble=0.02)
    for target in (2, 13):
        tx, ty = GRID[target]
        x[g == target] = [face.frame(tx, ty - 0.3 if ty > 0.5 else ty + 0.3) for _ in range((g == target).sum())]
    m = fit(x, y, g)
    assert m.n_dropped == 2 and m.n_targets == len(GRID) - 2
    clean = fit(*calibration_set(FakeFace(3), GRID, wobble=0.02))
    assert clean.n_dropped == 0
    f = FakeFace(5)
    for gy in (0.1, 0.5, 0.9):  # and the model is as good as one fitted without them
        frames = [f.frame(0.5, gy) for _ in range(30)]
        assert abs(np.mean([m.predict(v)[1] for v in frames]) - np.mean([clean.predict(v)[1] for v in frames])) < 0.04


def test_accuracy_figure_is_honest():
    """The reported error tracks how repeatable the fixations really were."""
    quiet = fit(*calibration_set(FakeFace(1), GRID, wobble=0.02))
    noisy = fit(*calibration_set(FakeFace(1), GRID, wobble=0.10))
    assert quiet.cv_rmse[1] < 0.05 < noisy.cv_rmse[1] < 0.16
    assert quiet.quality() == "Excellent" and noisy.quality() in ("Good", "Fair")


def test_clean_fixation_drops_blinks_and_glances():
    face = FakeFace(3)
    x, y, g = calibration_set(face, GRID, frames=24)
    keep = np.ones(len(x), dtype=bool)
    glances_kept = 0
    for target in range(len(GRID)):
        idx = np.nonzero(g == target)[0]
        tx, ty = GRID[target]
        x[idx[3:6]] = [face.frame(tx, ty, blink=True) for _ in range(3)]
        away = 1.0 - ty if abs(ty - 0.5) > 0.2 else 1.3  # a look well away from the target
        x[idx[10:13]] = [face.frame(tx, away) for _ in range(3)]
        keep[idx] = clean_fixation(x[idx])
        assert not keep[idx[3:6]].any(), "blink frames kept"
        glances_kept += int(keep[idx[10:13]].sum())
    assert glances_kept <= 0.15 * 3 * len(GRID)  # noise lets the odd one through
    assert keep.mean() > 0.6  # without throwing the good frames away
    m = fit(x[keep], y[keep], g[keep])
    assert m.cv_rmse[1] < 0.08
    assert m.aperture_min > 0.008  # a real blink is below the learned floor


def test_fit_rejects_too_few_targets():
    x, y, g = calibration_set(FakeFace(4), GRID[:4])
    with pytest.raises(CalibrationError):
        fit(x, y, g)


def test_model_save_load(tmp_path, model):
    path = tmp_path / "m.json"
    model.offset = np.array([0.01, -0.02])
    model.save(path)
    m2 = GazeModel.load(path)
    f = FakeFace(5).frame(0.3, 0.8)
    assert np.allclose(m2.predict(f), model.predict(f))
    assert GazeModel.load(tmp_path / "missing.json") is None


def test_one_euro_smooths_and_tracks():
    f = OneEuro(0.7, 0.5)
    rng = np.random.default_rng(0)
    out = [f(i / 30, 0.5 + rng.normal(0, 0.03)) for i in range(120)]
    assert np.std(out[30:]) < 0.012  # noise cut by well over half
    for i in range(120, 132):  # then a jump: must mostly arrive within 0.4 s
        y = f(i / 30, 0.9 + rng.normal(0, 0.03))
    assert y > 0.8


def run_pipeline(model, script, fps=30, seed=11):
    """script: list of (seconds, gx, gy, blink). Returns list of Gaze."""
    face = FakeFace(seed)
    pipe = GazePipeline(model)
    out, t = [], 0.0
    for dur, gx, gy, blink in script:
        for _ in range(int(round(dur * fps))):
            vals = None if gx is None else face.frame(gx, gy, blink=blink)
            out.append(pipe.push(t, vals))
            t += 1 / fps
    return out


def test_pipeline_ignores_blinks(model):
    script = [(1.5, 0.5, 0.5, False), (0.2, 0.5, 0.5, True), (1.5, 0.5, 0.5, False)]
    out = run_pipeline(model, script)
    ys = np.array([g.y for g in out[20:]])
    assert all(g.valid for g in out[20:])
    assert any(g.state == BLINK for g in out)
    assert np.abs(ys - 0.5).max() < 0.07, np.abs(ys - 0.5).max()
    # Without the blink veto the same frames would read as far below the dead zone.
    assert model.predict(FakeFace(0).frame(0.5, 0.5, blink=True))[1] > 0.75


def test_pipeline_goes_invalid_when_eyes_stay_closed_or_face_lost(model):
    out = run_pipeline(model, [(1.0, 0.5, 0.9, False), (1.5, 0.5, 0.9, True)])
    assert out[35].valid and not out[-1].valid  # held briefly, then given up on
    out = run_pipeline(model, [(1.0, 0.5, 0.9, False), (1.5, None, None, False)])
    assert not out[-1].valid


def test_pipeline_pauses_fast_when_the_face_goes_and_waits_for_it_to_settle(model):
    # Frames 0-29 with a face, 30-59 without, then back. Entry n is what came out when frame n went in.
    out = run_pipeline(model, [(1.0, 0.5, 0.9, False), (1.0, None, None, False), (1.5, 0.5, 0.9, False)])
    assert out[31].valid  # two missing frames could still be a hiccup of the tracker...
    assert not out[32].valid and out[32].state == NO_FACE  # ...the third says the face has gone
    assert not out[70].valid and out[70].state == NO_FACE  # back in view for a third of a second: not yet
    assert out[80].valid and out[80].state == "ok"
    # Nothing measured in the last instants before the face went is passed on.
    assert max(g.t for g in out[:60] if g.state == "ok") < 1.0 - 1.5 / 30
    # A dropped frame or two is not a face leaving, at either of the camera's frame rates.
    for fps in (30, 15):
        out = run_pipeline(model, [(1.0, 0.5, 0.9, False), (2 / fps, None, None, False), (1.0, 0.5, 0.9, False)], fps=fps)
        assert all(g.valid for g in out[10:])
    # Three in a row pause it, but so short a gap does not earn the wait on the way back.
    out = run_pipeline(model, [(1.0, 0.5, 0.9, False), (0.1, None, None, False), (1.0, 0.5, 0.9, False)])
    assert not out[32].valid and out[36].valid and all(g.valid for g in out[36:])


def test_pipeline_pauses_while_the_face_is_cut_off_by_the_picture_edge(model):
    face, pipe, out = FakeFace(5), GazePipeline(model), []

    def feed(seconds, in_frame, room=1.5):
        for _ in range(int(seconds * 30)):
            v = face.frame(0.5, 0.9)
            v[ft.N_FEATURES + ft.A["in_frame"]] = in_frame
            v[ft.N_FEATURES + ft.A["eye_room"]] = room
            out.append(pipe.push(len(out) / 30, v))

    feed(1.0, 1.0)
    assert out[-1].valid
    feed(1.0, 0.80)  # a fifth of the face below the picture
    assert not out[-1].valid and out[-1].state == EDGE
    feed(1.0, 0.87)  # better, but it has to come back by a margin
    assert not out[-1].valid and out[-1].state == EDGE
    feed(1.0, 0.95)
    assert out[-1].valid and out[-1].state == "ok"
    feed(0.3, 0.86)  # ...and once back, a little less is fine again: no flicker at the limit
    assert out[-1].valid
    feed(1.0, 1.0, room=0.1)  # eyes at the very edge: cut off, whatever the rest of the face does
    assert not out[-1].valid and out[-1].state == EDGE
    for _ in range(10):  # ...and then out of the picture altogether: the reason follows
        out.append(pipe.push(len(out) / 30, None))
    assert not out[-1].valid and out[-1].state == NO_FACE
    # A recording from before framing was measured has no such columns: it is taken as in view.
    old = GazePipeline(model)
    seen = [old.push(i / 30, face.frame(0.5, 0.5)[: ft.N_FEATURES + 3]) for i in range(30)]
    assert all(g.valid for g in seen[5:])


def test_scrolling_stops_soon_after_the_face_leaves(model):
    """Camera frames at 30 a second, the scroll loop at 120: looking at the
    bottom, scrolling at speed, then the face is gone."""
    face, pipe, ctrl = FakeFace(3), GazePipeline(model), ScrollController(ScrollParams())
    gaze, after, stopped_at = None, 0, None
    for k in range(int(4.0 * 120)):
        t = k / 120
        if k % 4 == 0:
            gaze = pipe.push(t, face.frame(0.5, 0.95) if t < 2.0 else None)
        xy = (gaze.x, gaze.y) if gaze is not None and gaze.valid else None
        points = ctrl.update(t, 1 / 120, xy, True)
        if t < 2.0:
            speed = ctrl.v
        else:
            after += points
            if stopped_at is None and ctrl.v == 0.0:
                stopped_at = t - 2.0
    assert speed > 500  # it really was scrolling
    assert stopped_at is not None and stopped_at < 0.6, stopped_at
    assert after < 0.2 * speed, (after, speed)  # coasts for less than a fifth of a second's worth


def test_lowered_lids_that_stay_low_are_believed_again(model):
    """Looking at the very bottom edge can push the lid cues past the blink
    thresholds. That must delay the estimate briefly, not blind it."""
    face = FakeFace(31)
    pipe = GazePipeline(model)
    out, t = [], 0.0
    for i in range(120):
        low = i >= 30
        v = face.frame(0.5, 1.0 if low else 0.5)
        if low:
            v[ft.N_FEATURES + ft.A["blink"]] = model.blink_thr + 0.1
        out.append(pipe.push(t, v))
        t += 1 / 30
    assert all(g.valid for g in out[10:])  # never drops out
    assert out[40].state == BLINK and out[40].y < 0.7  # first read as a blink: held
    settled = [g for g in out if g.t > 1.0 + 0.9]
    assert all(g.state == "ok" and g.y > 0.85 for g in settled)


def test_pipeline_follows_a_look_to_the_bottom(model):
    out = run_pipeline(model, [(1.0, 0.5, 0.5, False), (1.0, 0.5, 0.95, False)])
    late = [g.y for g in out if 1.35 < g.t < 1.45]
    assert min(late) > 0.8, late  # arrived within ~0.4 s of the eye movement


def drive(ctrl, script, hz=120):
    """script: list of (seconds, gaze_xy_or_None, active). Returns (times, points, speeds)."""
    t, ts, pts, vs = 0.0, [], [], []
    for dur, xy, active in script:
        for _ in range(int(round(dur * hz))):
            t += 1 / hz
            pts.append(ctrl.update(t, 1 / hz, xy, active))
            ts.append(t)
            vs.append(ctrl.v)
    return np.array(ts), np.array(pts), np.array(vs)


def test_dead_zone_does_nothing():
    c = ScrollController()
    for y in (0.31, 0.5, 0.69):
        _, pts, _ = drive(c, [(2.0, (0.5, y), True)])
        assert pts.sum() == 0


def test_bottom_scrolls_down_top_scrolls_up():
    _, pts, vs = drive(ScrollController(), [(2.0, (0.5, 0.97), True)])
    assert pts.sum() > 1000 and vs[-1] == pytest.approx(1300, rel=0.02)
    _, pts, vs = drive(ScrollController(), [(2.0, (0.5, 0.03), True)])
    assert pts.sum() < -1000 and vs[-1] == pytest.approx(-1300, rel=0.02)


def test_speed_grows_with_depth_and_starts_at_zero():
    speeds = []
    for y in (0.705, 0.75, 0.85, 0.95):
        _, _, vs = drive(ScrollController(), [(3.0, (0.5, y), True)])
        speeds.append(vs[-1])
    assert speeds[0] < 5 and speeds == sorted(speeds) and speeds[1] < 80


def test_glance_does_not_scroll():
    c = ScrollController()
    _, pts, _ = drive(c, [(0.18, (0.5, 0.98), True), (1.0, (0.5, 0.5), True)])
    assert pts.sum() == 0


def test_motion_is_smooth_and_stops_cleanly():
    c = ScrollController()
    ts, pts, vs = drive(c, [(1.5, (0.5, 0.97), True), (1.0, (0.5, 0.5), True)])
    accel = np.diff(vs) * 120
    assert np.abs(np.diff(vs)).max() < 0.08 * 1300  # no steps in speed
    assert np.abs(np.diff(accel)).max() * 120 < 6e5  # and none in acceleration either
    assert vs.min() >= 0.0  # never reverses while stopping
    stop = ts[len(ts) - 1 - np.argmax(vs[::-1] > 0)] - 1.5
    assert 0.15 < stop < 0.6, stop
    assert pts[-30:].sum() == 0
    # Points emitted match the distance travelled.
    assert abs(pts.sum() - np.sum(vs) / 120) <= 1.0


def test_off_page_and_invalid_gaze_stop_scrolling():
    for xy in ((0.5, 1.6), (0.5, -0.6), (1.5, 0.9), None):
        c = ScrollController()
        _, pts, vs = drive(c, [(1.0, (0.5, 0.95), True), (1.0, xy, True)])
        assert vs[-1] == 0.0 and pts[-20:].sum() == 0, xy


def test_pause_glides_to_stop_and_resume_needs_dwell():
    c = ScrollController()
    _, _, vs = drive(c, [(1.0, (0.5, 0.95), True), (0.6, (0.5, 0.95), False)])
    assert vs[-1] == 0.0
    _, pts, _ = drive(c, [(0.1, (0.5, 0.95), True)])
    assert pts.sum() == 0


def test_brief_zone_exit_keeps_dwell_credit():
    c = ScrollController()
    _, _, vs = drive(c, [(1.0, (0.5, 0.9), True), (0.1, (0.5, 0.69), True), (0.05, (0.5, 0.9), True)])
    assert c.target > 0  # no fresh dwell needed after a 100 ms dip


def test_reverse_and_custom_zones():
    c = ScrollController(ScrollParams(reverse=True))
    _, pts, _ = drive(c, [(1.5, (0.5, 0.97), True)])
    assert pts.sum() < 0
    c = ScrollController(ScrollParams(dead_top=0.4, dead_bottom=0.6))
    _, pts, _ = drive(c, [(1.5, (0.5, 0.66), True)])
    assert pts.sum() > 0


# --- calibration session ----------------------------------------------------
from eyescroll import calibration as cal


def run_session(face, session, fps=30, look=None, blink_every=None, early_stare=False):
    """Play a whole calibration against a fake face that follows the dot."""
    t = 100.0
    session.begin(t)
    n = 0
    while session.phase == cal.POINTS:
        t += 1 / fps
        n += 1
        d = session.dot(t - 0.08)  # eyes trail the dot slightly
        if d is not None:
            gx, gy = look(d, t) if look else (d[0], d[1])
            if early_stare and t - session.t0 < 6.0:
                gy -= 0.2  # wide-eyed at the start: reads as looking higher
            blink = bool(blink_every and n % blink_every < 4)
            session.add_sample(t - 0.05, face.frame(gx, gy, blink=blink))
        session.tick(t)
    return session


def test_calibration_grid_covers_the_screen_once():
    pts = cal.grid(top=0.05)
    assert len(pts) == 21 and len(set(pts)) == 21
    assert min(p[1] for p in pts) == 0.05 and max(p[1] for p in pts) == 0.97
    order = np.arange(len(pts))
    for axis in (0, 1):  # no sweep across the screen in time, either way
        assert abs(np.corrcoef(order, [p[axis] for p in pts])[0, 1]) < 0.15
    rows = [p[1] for p in pts]
    assert all(a != b for a, b in zip(rows, rows[1:]))  # never the same row twice running


def test_calibration_session_end_to_end():
    s = run_session(FakeFace(21), cal.CalibrationSession(), blink_every=95)
    assert s.phase == cal.RESULT, s.error
    assert s.model.n_targets >= 19 and s.model.cv_rmse[1] < 0.07
    face = FakeFace(22)
    for gy in (0.1, 0.5, 0.9):
        pred = np.mean([s.model.predict(face.frame(0.5, gy))[1] for _ in range(30)])
        assert abs(pred - gy) < 0.07
    assert set(np.unique(s.raw["label"])) >= {-2, 0, 20}


def test_calibration_ignores_the_wide_eyed_start():
    """The first seconds read 0.2 too high; the warm-up dots absorb that."""
    s = run_session(FakeFace(24), cal.CalibrationSession(), early_stare=True)
    assert s.phase == cal.RESULT and s.model.cv_rmse[1] < 0.07
    face = FakeFace(25)
    for gy in (0.1, 0.5, 0.9):
        pred = np.mean([s.model.predict(face.frame(0.5, gy))[1] for _ in range(30)])
        assert abs(pred - gy) < 0.07


def test_calibration_dot_path_is_continuous():
    s = cal.CalibrationSession()
    s.begin(0.0)
    prev, t = s.dot(0.0), 0.0
    while s.phase == cal.POINTS:
        t += 1 / 120
        s.tick(t)
        d = s.dot(t)
        if d is None:
            break
        assert abs(d[0] - prev[0]) < 0.03 and abs(d[1] - prev[1]) < 0.03
        assert 0.0 <= d[2] <= 1.0
        prev = d
    assert 35 < t < 45  # the routine takes about as long as the intro says


def test_calibration_fails_cleanly_without_a_face():
    s = cal.CalibrationSession()
    s.begin(0.0)
    t = 0.0
    while s.phase == cal.POINTS:
        t += 0.1
        s.tick(t)
    assert s.phase == cal.FAILED and s.error


def test_calibration_fails_when_user_ignores_the_dot():
    """Staring at one spot gives no signal: the result must not look good."""
    s = run_session(FakeFace(23), cal.CalibrationSession(), look=lambda d, t: (0.5, 0.5))
    assert s.phase == cal.FAILED or s.model.quality() == "Poor"


# --- shortcuts ------------------------------------------------------------------
def test_shortcut_parsing_and_labels():
    from eyescroll import hotkeys as hk

    combo = hk.parse("option+shift+s")
    assert combo == hk.Combo("S", hk.OPTION | hk.SHIFT)
    assert combo.label == "⌥⇧S"
    assert combo.menu_equivalent == ("s", (1 << 19) | (1 << 17))
    # Other spellings of the same thing, and macOS's modifier order in the label.
    assert hk.parse("Alt-Shift-S") == combo
    assert hk.parse(" ⌥ + ⇧ + s ") == combo
    assert hk.parse("cmd+shift+ctrl+option+f6").label == "⌃⌥⇧⌘F6"
    assert hk.parse("ctrl+option+space").label == "⌃⌥Space"
    assert hk.parse("f19") == hk.Combo("F19", 0)  # a function key needs no modifier
    assert hk.parse("f12").menu_equivalent[0] == chr(0xF704 + 11)
    for bad in ("", "s", "shift+s", "option+", "hyper+s", "option+shift+ß"):
        with pytest.raises(ValueError):
            hk.parse(bad)
    # Every default must be a valid, distinct shortcut.
    from eyescroll.config import DEFAULT_KEYS

    assert len({hk.parse(spec) for spec in DEFAULT_KEYS.values()}) == len(DEFAULT_KEYS)


def test_settings_keep_shortcuts_sane(tmp_path, monkeypatch):
    import json

    from eyescroll import config

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    assert config.Settings.load().keys == config.DEFAULT_KEYS  # no file yet
    (tmp_path / "settings.json").write_text(json.dumps({"speed": "Fast"}))
    assert config.Settings.load().keys == config.DEFAULT_KEYS  # a file from before shortcuts were settable
    (tmp_path / "settings.json").write_text(json.dumps({"keys": {"toggle": "f6", "overlay": "", "calibrate": 7, "x": "y"}}))
    keys = config.Settings.load().keys
    assert keys["toggle"] == "f6" and keys["overlay"] == ""  # changed, and switched off
    assert keys["calibrate"] == config.DEFAULT_KEYS["calibrate"]  # nonsense falls back
    assert keys["stop"] == config.DEFAULT_KEYS["stop"]  # added since that file was written
    assert set(keys) == set(config.DEFAULT_KEYS)


# --- running as Eyescroll.app ---------------------------------------------------
def test_app_bundle_starts_itself_as_the_camera_worker(monkeypatch, capsys):
    import sys

    import eyescroll
    from eyescroll import source

    assert source.worker_command() == [sys.executable, "-m", "eyescroll.tracker"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert source.worker_command() == [sys.executable, "--tracker"]  # no python inside the bundle
    # ...and the app's entry point hands such a start to the worker, arguments intact.
    with pytest.raises(SystemExit) as stop:
        eyescroll.main(["--tracker", "--help"])
    assert stop.value.code == 0
    assert "--fd" in capsys.readouterr().out


def test_open_at_login_switch(capsys):
    import eyescroll
    from eyescroll import login

    class Item:  # stands in for the macOS login item
        def __init__(self, status=0, refuse=False, approval=False):
            self.state, self.refuse, self.approval, self.calls = status, refuse, approval, []

        def status(self):
            return self.state

        def registerAndReturnError_(self, _):
            self.calls.append("register")
            if not self.refuse:
                self.state = login.NEEDS_APPROVAL if self.approval else login.ENABLED
            return not self.refuse, None

        def unregisterAndReturnError_(self, _):
            self.calls.append("unregister")
            self.state = 0
            return True, None

    item = Item()
    assert not login.enabled(item)
    assert login.set_enabled(True, item) == "" and login.enabled(item)
    assert login.set_enabled(True, item) == ""  # already on: macOS is not asked twice
    assert login.set_enabled(False, item) == "" and not login.enabled(item)
    assert login.set_enabled(False, item) == ""
    assert item.calls == ["register", "unregister"]
    assert login.set_enabled(True, Item(refuse=True)) == "macOS refused"
    assert "Login Items" in login.set_enabled(True, Item(approval=True))

    # A copy run from a terminal is not an app macOS could open: say so, change nothing.
    assert not login.available() and not login.enabled()
    assert eyescroll.main(["--open-at-login", "on"]) == 1
    assert "only Eyescroll.app" in capsys.readouterr().err
    assert eyescroll.main(["--open-at-login", "status"]) == 1


# --- hotkeys (macOS only) -----------------------------------------------------
def test_hotkey_dispatch_reaches_python():
    """Send a synthetic Carbon hot-key event through the real handler chain."""
    import ctypes
    import sys

    if sys.platform != "darwin":
        pytest.skip("macOS only")
    from eyescroll import hotkeys as hk

    keys = hk.HotKeys()
    fired = []
    a = keys.register("G", hk.CONTROL | hk.OPTION | hk.CMD | hk.SHIFT, lambda: fired.append("a"))
    b = keys.register("R", hk.CONTROL | hk.OPTION | hk.CMD | hk.SHIFT, lambda: fired.append("b"))
    if a is None or b is None:
        keys.unregister_all()
        pytest.skip("test hotkeys are taken on this machine")

    c = keys._carbon
    c.CreateEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double,
                              ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    c.SetEventParameter.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_ulong, ctypes.c_void_p]
    c.SendEventToEventTarget.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    c.ReleaseEvent.argtypes = [ctypes.c_void_p]

    def press(ident):
        ev = ctypes.c_void_p()
        assert c.CreateEvent(None, hk._K_EVENT_CLASS_KEYBOARD, hk._K_EVENT_HOTKEY_PRESSED, 0.0, 0, ctypes.byref(ev)) == 0
        hkid = hk._EventHotKeyID(hk._SIGNATURE, ident)
        assert c.SetEventParameter(ev, hk._K_EVENT_PARAM_DIRECT_OBJECT, hk._TYPE_EVENT_HOTKEY_ID,
                                   ctypes.sizeof(hkid), ctypes.byref(hkid)) == 0
        c.SendEventToEventTarget(ev, keys._target)
        c.ReleaseEvent(ev)

    press(b)
    press(a)
    assert fired == ["b", "a"]
    keys.unregister(b)
    press(b)  # unregistered: no action left to call
    assert fired == ["b", "a"]
    keys.unregister_all()
    assert not keys._refs and not keys._actions


# --- overlay motion -----------------------------------------------------------
def test_spring_settles_without_overshoot_when_critically_damped():
    from eyescroll.hud import Spring

    s = Spring(0.0, response=0.3)
    s.target = 1.0
    xs = [s.step(1 / 120) for _ in range(120)]
    assert max(xs) <= 1.0 + 1e-9 and xs[-1] == pytest.approx(1.0, abs=2e-3)
    assert all(b >= a for a, b in zip(xs, xs[1:]))  # monotonic
    assert 0.8 < xs[35] < 1.0  # mostly there after about one response time


def test_spring_is_independent_of_frame_rate_and_interruptible():
    from eyescroll.hud import Spring

    a, b = Spring(0.0, response=0.34, damping=0.78), Spring(0.0, response=0.34, damping=0.78)
    a.target = b.target = 1.0
    for _ in range(24):
        a.step(1 / 120)
    for _ in range(12):
        b.step(1 / 60)
    assert a.x == pytest.approx(b.x, abs=1e-9) and a.v == pytest.approx(b.v, abs=1e-6)
    peak = max(a.step(1 / 120) for _ in range(240))
    assert 1.0 < peak < 1.08  # a slight settle, not a bounce
    # Retarget mid-flight: position and velocity carry over, so there is no jump.
    c = Spring(0.0, response=0.3)
    c.target = 1.0
    for _ in range(9):
        c.step(1 / 120)
    previous = c.x
    before = c.step(1 / 120)
    c.target = 0.0
    after = c.step(1 / 120)
    assert before < after < before + (before - previous)  # still coasting up, already slowing
    for _ in range(240):
        c.step(1 / 120)
    assert c.x == pytest.approx(0.0, abs=2e-3)
