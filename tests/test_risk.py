"""StampedeRiskClassifier: gates, monotonicity, configurable cut-offs, dwell/cooldown."""
import pytest

from src.features import StampedeRiskClassifier, score_to_stage

HIGH = dict(count_sma=100, max_pressure_sma=450000.0, peak_density_sma=18.0,
            turbulence_index_sma=0.0, flow_coherence_sma=0.0)
LOW = dict(count_sma=0, max_pressure_sma=0.0, peak_density_sma=0.0,
           turbulence_index_sma=0.0, flow_coherence_sma=0.0)


def metrics(count=100, p=0.0, dens=0.0, turb=0.0, coh=0.0, t=None):
    m = dict(count_sma=count, max_pressure_sma=p, peak_density_sma=dens,
             turbulence_index_sma=turb, flow_coherence_sma=coh)
    if t is not None:
        m["time_sec"] = t
    return m


def stage_of(**kw):
    return StampedeRiskClassifier().evaluate(metrics(**kw))["alert_stage"]


def test_below_count_floor_always_normal(cfg_restore):
    floor = cfg_restore.RISK_COUNT_FLOOR
    out = StampedeRiskClassifier().evaluate(metrics(count=floor - 1, p=450000.0, dens=18.0))
    assert out["alert_name"] == "NORMAL" and out["risk_score_sma"] == 0.0
    assert stage_of(count=floor, p=450000.0, dens=18.0) == 3


def test_physics_gate_forces_normal():
    # pressure below 20% of P_CRIT and density below 3
    assert stage_of(p=1000.0, dens=2.0) == 0


def test_result_keys_are_stable_across_gates():
    clf = StampedeRiskClassifier()
    gated = clf.evaluate(metrics(count=0))
    live = clf.evaluate(metrics(p=450000.0, dens=18.0))
    assert set(gated) == set(live)


def test_stage_monotonic_in_pressure():
    stages = [stage_of(p=p, dens=10.0) for p in range(0, 450001, 15000)]
    assert stages == sorted(stages)
    assert stages[-1] > stages[0]


def test_stage_monotonic_in_density():
    stages = [stage_of(p=200000.0, dens=d / 2.0) for d in range(0, 41)]
    assert stages == sorted(stages)


def test_ramp_goes_normal_to_critical():
    clf = StampedeRiskClassifier()
    seen = []
    for i in range(21):
        f = i / 20.0
        seen.append(clf.evaluate(metrics(p=450000.0 * f, dens=18.0 * f))["alert_stage"])
    assert seen[0] == 0 and seen[-1] == 3
    assert seen == sorted(seen)
    assert {0, 3} <= set(seen)


@pytest.mark.parametrize("score,stage", [
    (0.0, 0), (0.2999, 0), (0.30, 1), (0.5499, 1), (0.55, 2), (0.7999, 2), (0.80, 3), (1.0, 3),
])
def test_default_boundaries(score, stage):
    assert score_to_stage(score) == stage


def exact_half_inputs(cfg_restore):
    """Inputs whose score is exactly 0.5: weight 1.0, density at crush limit, sigmoid mid == raw."""
    cfg_restore.RISK_WEIGHT_DENSITY = 1.0
    cfg_restore.RISK_SIGMOID_MID = 1.0
    return metrics(p=0.0, dens=cfg_restore.RISK_DENS_CRIT)


def test_evaluate_boundary_is_inclusive(cfg_restore):
    m = exact_half_inputs(cfg_restore)
    cfg_restore.ALERT_WATCH, cfg_restore.ALERT_WARNING, cfg_restore.ALERT_CRITICAL = 0.3, 0.5, 0.8
    out = StampedeRiskClassifier().evaluate(m)
    assert out["risk_score_sma"] == 0.5 and out["alert_stage"] == 2
    cfg_restore.ALERT_WARNING = 0.5000001
    assert StampedeRiskClassifier().evaluate(m)["alert_stage"] == 1


def test_changing_alert_warning_changes_stage(cfg_restore):
    m = metrics(p=45000.0, dens=18.0)  # score about 0.45
    clf_default = StampedeRiskClassifier().evaluate(m)
    assert 0.40 < clf_default["risk_score_sma"] < 0.55
    assert clf_default["alert_name"] == "WATCH"
    cfg_restore.ALERT_WARNING = 0.40
    assert StampedeRiskClassifier().evaluate(m)["alert_name"] == "WARNING"


def test_density_weight_changes_score(cfg_restore):
    m = metrics(p=0.0, dens=18.0)
    low_w = None
    cfg_restore.RISK_WEIGHT_DENSITY = 0.1
    low_w = StampedeRiskClassifier().evaluate(m)["risk_score_sma"]
    cfg_restore.RISK_WEIGHT_DENSITY = 0.9
    high_w = StampedeRiskClassifier().evaluate(m)["risk_score_sma"]
    assert high_w > low_w


def test_coherent_flow_scores_lower_than_chaotic():
    chaotic = StampedeRiskClassifier().evaluate(metrics(p=450000.0, dens=10.0, coh=0.0))
    coherent = StampedeRiskClassifier().evaluate(metrics(p=450000.0, dens=10.0, coh=0.95))
    assert coherent["risk_score_sma"] < chaotic["risk_score_sma"]


# -- dwell / cooldown with synthetic ticks --------------------------------------

def feed(clf, seq):
    """seq: list of (time, metrics dict) -> list of reported stages."""
    return [clf.evaluate({**m, "time_sec": t})["alert_stage"] for t, m in seq]


def test_no_dwell_escalates_immediately():
    clf = StampedeRiskClassifier()
    assert feed(clf, [(0.0, LOW), (0.25, HIGH)]) == [0, 3]


def test_dwell_delays_escalation(cfg_restore):
    cfg_restore.ALERT_MIN_DWELL_SEC = 2.0
    clf = StampedeRiskClassifier()
    ticks = [(i * 0.25, HIGH) for i in range(12)]  # 0.0 .. 2.75
    stages = feed(clf, ticks)
    assert stages[:8] == [0] * 8          # t < 2.0 still NORMAL
    assert stages[8] == 3                 # t == 2.0 held long enough


def test_dwell_ignores_short_spike(cfg_restore):
    cfg_restore.ALERT_MIN_DWELL_SEC = 2.0
    clf = StampedeRiskClassifier()
    seq = []
    for i in range(20):
        seq.append((i * 0.25, HIGH if i % 4 == 0 else LOW))  # one high tick per second
    assert set(feed(clf, seq)) == {0}


def test_dwell_reports_lowest_stage_held(cfg_restore):
    cfg_restore.ALERT_MIN_DWELL_SEC = 1.0
    mid = metrics(p=45000.0, dens=18.0)    # WATCH (stage 1)
    clf = StampedeRiskClassifier()
    seq = [(0.0, mid), (0.25, HIGH), (0.5, mid), (0.75, HIGH), (1.0, HIGH)]
    stages = feed(clf, seq)
    assert stages[-1] == 1                  # only stage 1 was held the whole second


def test_cooldown_delays_deescalation(cfg_restore):
    cfg_restore.ALERT_COOLDOWN_SEC = 2.0
    clf = StampedeRiskClassifier()
    stages = feed(clf, [(0.0, HIGH)] + [(0.25 * i, LOW) for i in range(1, 12)])
    assert stages[0] == 3
    assert stages[1:8] == [3] * 7          # t 0.25 .. 1.75 still CRITICAL
    assert stages[8] == 3                  # t == 2.0, only 1.75s since first low tick
    assert stages[9] == 0                  # t == 2.25, 2.0s since first low tick at 0.25
    assert stages[-1] == 0


def test_cooldown_resets_when_risk_returns(cfg_restore):
    cfg_restore.ALERT_COOLDOWN_SEC = 2.0
    clf = StampedeRiskClassifier()
    seq = [(0.0, HIGH), (0.5, LOW), (1.0, LOW), (1.5, HIGH), (2.0, LOW), (3.0, LOW), (4.0, LOW)]
    stages = feed(clf, seq)
    assert stages[:5] == [3, 3, 3, 3, 3]
    assert stages[5] == 3                   # only 1.0s since the new low run began
    assert stages[6] == 0                   # 2.0s since 2.0
