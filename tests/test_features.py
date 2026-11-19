"""Unit tests for tracking, density, motion and feature extraction with synthetic detections.
No model, no video."""
import numpy as np
import pytest

from src.features import (
    CrowdDynamicsEngine,
    FastCentroidTracker,
    PerspectiveGridEstimator,
    RollingMetrics,
    ScaleAdaptiveKDE,
    extract_features,
)

DT = 0.25
FRAME_H, FRAME_W = 360, 640


def pts(*xy):
    return np.array(xy, dtype=np.float32).reshape(-1, 2)


def sc(n, v=24.0):
    return np.full(n, v, dtype=np.float32)


def empty_update(tracker, t):
    return tracker.update(np.empty((0, 2), np.float32), np.empty(0, np.float32), t)


def make_pipeline():
    return (
        RollingMetrics(),
        PerspectiveGridEstimator(),
        FastCentroidTracker(),
        CrowdDynamicsEngine((FRAME_H, FRAME_W)),
    )


def run_extract(boxes, confs=None, pipeline=None, t=0.0):
    rolling, grid, tracker, dyn = pipeline or make_pipeline()
    if confs is None:
        confs = np.full(len(boxes), 0.9, dtype=np.float32)
    return extract_features(boxes, confs, FRAME_H, FRAME_W, rolling, grid, tracker, dyn, t)


# -- Tracker ------------------------------------------------------------------

def test_tracker_keeps_id_for_constant_velocity_box():
    trk = FastCentroidTracker()
    ids_seen = set()
    for i in range(20):
        _, ids = trk.update(pts((50 + 8 * i, 100)), sc(1), i * DT)
        ids_seen.add(int(ids[0]))
    assert ids_seen == {0}
    assert len(trk.tracks) == 1


def test_tracker_velocity_within_10_percent_of_truth():
    trk = FastCentroidTracker()
    step_px = 8.0
    true_v = step_px / DT  # 32 px/s
    vel = None
    for i in range(20):
        vel, _ = trk.update(pts((50 + step_px * i, 100)), sc(1), i * DT)
    assert vel[0][0] == pytest.approx(true_v, rel=0.10)
    assert abs(vel[0][1]) < 0.1 * true_v


def test_tracker_two_boxes_crossing_keep_ids():
    trk = FastCentroidTracker()
    ida = idb = None
    for i in range(30):
        a = (20 + 10 * i, 100)    # moves right
        b = (320 - 10 * i, 140)   # moves left, crosses a's x position around i=15
        _, ids = trk.update(pts(a, b), sc(2), i * DT)
        if i == 0:
            ida, idb = int(ids[0]), int(ids[1])
        else:
            assert (int(ids[0]), int(ids[1])) == (ida, idb), f"IDs swapped at step {i}"
    assert ida != idb


def test_tracker_survives_up_to_max_misses_then_drops():
    trk = FastCentroidTracker(max_misses=6)
    trk.update(pts((100, 100)), sc(1), 0.0)
    t = 0.0
    for _ in range(6):
        t += DT
        empty_update(trk, t)
    assert len(trk.tracks) == 1, "track must survive 6 missing ticks"
    t += DT
    _, ids = trk.update(pts((100, 100)), sc(1), t)
    assert int(ids[0]) == 0, "same ID after 6 missed ticks"

    trk2 = FastCentroidTracker(max_misses=6)
    trk2.update(pts((100, 100)), sc(1), 0.0)
    t = 0.0
    for _ in range(7):
        t += DT
        empty_update(trk2, t)
    assert len(trk2.tracks) == 0, "track must be dropped on the 7th miss"
    t += DT
    _, ids = trk2.update(pts((100, 100)), sc(1), t)
    assert int(ids[0]) == 1, "dropped track's ID must not be reused"


def test_tracker_ids_never_reused():
    trk = FastCentroidTracker(max_misses=1)
    seen = []
    t = 0.0
    for i in range(10):
        # Boxes jump far away every time so each tick spawns a fresh track.
        _, ids = trk.update(pts((50 + 300 * (i % 2), 50 + 20 * i)), sc(1, 8.0), t)
        seen.extend(int(x) for x in ids)
        t += DT
        empty_update(trk, t)
        t += DT
        empty_update(trk, t)
        t += DT
    assert len(seen) == len(set(seen))
    assert seen == sorted(seen)


def test_tracker_velocity_correct_after_occlusion_gap():
    """After a 2-tick dropout the velocity must still reflect the true speed."""
    trk = FastCentroidTracker()
    step_px = 8.0
    true_v = step_px / DT
    x = 50.0
    t = 0.0
    for _ in range(8):
        trk.update(pts((x, 100)), sc(1), t)
        x += step_px
        t += DT
    for _ in range(2):  # lost for two ticks
        empty_update(trk, t)
        x += step_px
        t += DT
    vel, ids = trk.update(pts((x, 100)), sc(1), t)
    assert int(ids[0]) == 0
    # Velocity is a 0.8/0.2 blend of the instantaneous estimate and the previous one.
    assert vel[0][0] == pytest.approx(true_v, rel=0.10)


def test_tracker_first_frame_zero_velocity_new_ids():
    trk = FastCentroidTracker()
    vel, ids = trk.update(pts((10, 10), (200, 50), (300, 90)), sc(3), 0.0)
    assert list(ids) == [0, 1, 2]
    assert np.all(vel == 0)


def test_tracker_reads_displacement_scale_live(cfg_restore):
    """Changing C.TRACK_MAX_DISPLACEMENT_SCALE changes association distance on the next update."""
    def second_id(scale):
        cfg_restore.TRACK_MAX_DISPLACEMENT_SCALE = scale
        trk = FastCentroidTracker()
        trk.update(pts((100, 100)), sc(1, 24.0), 0.0)
        _, ids = trk.update(pts((160, 100)), sc(1, 24.0), DT)  # 60 px jump
        return int(ids[0])

    assert second_id(4.0) == 0   # allowed 96 px: same track
    assert second_id(1.0) == 1   # allowed 24 px: too far, new track


def test_tracker_empty_detections_no_tracks_ok():
    trk = FastCentroidTracker()
    vel, ids = empty_update(trk, 0.0)
    assert len(vel) == 0 and len(ids) == 0
    vel, ids = empty_update(trk, DT)
    assert len(ids) == 0


# -- Rolling metrics / grid / KDE ---------------------------------------------

def test_rolling_metrics_only_scoped_keys():
    r = RollingMetrics(window_size=4, keys=["count"])
    for v in (10, 20, 30):
        out = r.update({"count": v, "other": 1.0})
    assert out["count_sma"] == pytest.approx(20.0)
    assert "other_sma" not in out
    assert out["count_std"] > 0


def test_rolling_metrics_window_cap():
    r = RollingMetrics(window_size=3, keys=["count"])
    for v in (100, 1, 1, 1):
        out = r.update({"count": v})
    assert out["count_sma"] == pytest.approx(1.0)


def test_grid_estimator_moves_toward_observed_and_floors(cfg_restore):
    g = PerspectiveGridEstimator(rows=4, alpha=0.5)
    before = g.baseline.copy()
    heights = np.array([40.0, 42.0], dtype=np.float32)
    cy = np.array([10.0, 20.0], dtype=np.float32)  # top row only
    out = g.update_and_get(heights, cy, 360)
    assert out[0] > before[0]
    assert np.allclose(out[1:], np.maximum(before[1:], cfg_restore.MIN_HEAD_HEIGHT))
    cfg_restore.MIN_HEAD_HEIGHT = 500.0
    assert np.all(g.update_and_get(heights, cy, 360) == 500.0)


def test_kde_splat_edges_do_not_crash():
    kde = ScaleAdaptiveKDE((FRAME_H, FRAME_W))
    shape = (kde.h, kde.w)
    d, vx, vy, v2 = (np.zeros(shape, np.float32) for _ in range(4))
    centers = pts((0, 0), (FRAME_W, FRAME_H), (-50, 100), (320, 180))
    kde.splat(d, vx, vy, v2, centers, sc(4), np.zeros((4, 2), np.float32))
    assert d.max() > 0


# -- extract_features -----------------------------------------------------------

def test_extract_count_matches_number_of_boxes(make_boxes):
    boxes = make_boxes([(300, 180), (330, 180), (300, 210), (330, 210), (315, 195)])
    metrics, dens, U, V, pres, ids, vel, kept = run_extract(boxes)
    assert metrics["count"] == 5
    assert len(ids) == 5 and len(kept) == 5 and vel.shape == (5, 2)


def test_peak_density_grows_as_boxes_are_packed(make_boxes):
    peaks = []
    for spacing in (60.0, 30.0, 15.0):
        centers = [(320 + spacing * (i - 2), 180) for i in range(5)]
        pipe = make_pipeline()
        # The perspective grid learns head size slowly (alpha 0.1); let it converge first.
        for k in range(40):
            metrics = run_extract(make_boxes(centers), pipeline=pipe, t=k * DT)[0]
        peaks.append(metrics["peak_density"])
    assert peaks[0] < peaks[1] < peaks[2]


def test_density_score_and_count_grow_with_more_heads(make_boxes):
    few = run_extract(make_boxes([(100, 100), (300, 100)]))[0]
    many = run_extract(make_boxes([(100 + 40 * i, 100) for i in range(8)]))[0]
    assert many["count"] > few["count"]
    assert many["density_score"] > few["density_score"]


def test_empty_detection_returns_zero_metrics_with_same_keys(make_boxes):
    full = run_extract(make_boxes([(100, 100), (200, 150)]))[0]
    empty_out = run_extract(np.empty((0, 4), np.float32))
    metrics = empty_out[0]
    assert set(metrics) == set(full)
    for k in ("count", "density_score", "peak_density", "danger_area_pct", "crowd_entropy",
              "max_pressure", "mean_momentum", "turbulence_index", "flow_coherence"):
        assert metrics[k] == 0
    assert len(empty_out[5]) == 0 and empty_out[7].shape == (0, 4)


def test_filters_drop_tiny_wide_and_low_confidence_boxes(make_boxes):
    good = make_boxes([(100, 100)], (20, 24))
    tiny = make_boxes([(200, 100)], (20, 1.0))        # height below MIN_HEAD_HEIGHT
    wide = make_boxes([(300, 100)], (100, 20))        # aspect ratio 5.0
    tall = make_boxes([(400, 100)], (8, 40))          # aspect ratio 0.2
    weak = make_boxes([(500, 100)], (80, 100))        # big head, conf below adaptive floor
    boxes = np.vstack([good, tiny, wide, tall, weak])
    confs = np.array([0.9, 0.9, 0.9, 0.9, 0.1], dtype=np.float32)
    metrics, *_rest, kept = run_extract(boxes, confs)
    assert metrics["count"] == 1
    assert kept.shape == (1, 4)
    assert np.allclose(kept[0], good[0])


def test_adaptive_confidence_can_be_disabled(make_boxes, cfg_restore):
    big = make_boxes([(300, 180)], (80, 100))
    confs = np.array([0.1], dtype=np.float32)
    assert run_extract(big, confs)[0]["count"] == 0          # adaptive floor 0.22 drops it
    cfg_restore.ENABLE_ADAPTIVE_CONF = False
    assert run_extract(big, confs)[0]["count"] == 1          # only CONF (0.02) applies


def test_confidence_below_base_floor_dropped_even_without_adaptive(make_boxes, cfg_restore):
    cfg_restore.ENABLE_ADAPTIVE_CONF = False
    cfg_restore.CONF = 0.5
    boxes = make_boxes([(100, 100), (200, 100)])
    metrics = run_extract(boxes, np.array([0.4, 0.6], dtype=np.float32))[0]
    assert metrics["count"] == 1


# -- Crowd dynamics -------------------------------------------------------------

def grid_heads(rows=4, cols=5, spacing=30.0, x0=200.0, y0=120.0):
    return pts(*[(x0 + c * spacing, y0 + r * spacing) for r in range(rows) for c in range(cols)])


def dyn_metrics(centers, velocities):
    eng = CrowdDynamicsEngine((FRAME_H, FRAME_W))
    dens, U, V, Mx, My, mom, pres = eng.compute(centers, sc(len(centers)), velocities)
    return eng.metrics(dens, Mx, My, mom, pres)


def test_aligned_motion_high_coherence_zero_pressure():
    centers = grid_heads()
    vel = np.tile(np.array([[40.0, 0.0]], np.float32), (len(centers), 1))
    m = dyn_metrics(centers, vel)
    assert m["flow_coherence"] > 0.9
    assert m["max_pressure"] < 1e-2


def test_opposing_motion_low_coherence_and_higher_pressure():
    centers = grid_heads()
    n = len(centers)
    aligned = np.tile(np.array([[40.0, 0.0]], np.float32), (n, 1))
    opposed = aligned.copy()
    opposed[np.arange(n) % 2 == 1] *= -1.0
    m_al = dyn_metrics(centers, aligned)
    m_op = dyn_metrics(centers, opposed)
    assert m_op["flow_coherence"] < 0.3
    assert m_op["max_pressure"] > m_al["max_pressure"]
    assert m_op["max_pressure"] > 1000.0


def test_stationary_crowd_has_density_but_no_motion_metrics():
    centers = grid_heads()
    m = dyn_metrics(centers, np.zeros((len(centers), 2), np.float32))
    assert m["peak_density"] > 1.0
    assert m["mean_momentum"] == 0 and m["max_pressure"] == 0 and m["flow_coherence"] == 0


def test_dynamics_empty_input_gives_zero_fields():
    eng = CrowdDynamicsEngine((FRAME_H, FRAME_W))
    out = eng.compute(np.empty((0, 2), np.float32), np.empty(0, np.float32), np.empty((0, 2), np.float32))
    assert all(np.all(a == 0) for a in out)
    m = eng.metrics(out[0], out[3], out[4], out[5], out[6])
    assert m["peak_density"] == 0 and m["crowd_entropy"] == 0


def test_danger_area_grows_with_density():
    sparse = dyn_metrics(grid_heads(spacing=80.0), np.zeros((20, 2), np.float32))
    packed = dyn_metrics(grid_heads(spacing=8.0), np.zeros((20, 2), np.float32))
    assert packed["danger_area_pct"] >= sparse["danger_area_pct"]
    assert packed["peak_density"] > sparse["peak_density"]
