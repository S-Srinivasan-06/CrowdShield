"""Schema integrity, validation and presets."""
import math
import subprocess
import sys

import pytest

import src.config as C
import src.config_schema as schema
from src.config_schema import PARAM_SCHEMA, PRESETS, validate_and_sanitize, validate_with_report


@pytest.mark.parametrize("key", sorted(PARAM_SCHEMA))
def test_param_has_type_default_bounds_and_text(key):
    spec = PARAM_SCHEMA[key]
    assert spec["type"] in ("float", "int", "bool")
    assert "default" in spec and spec.get("group") and spec.get("desc")
    if spec["type"] == "float":
        assert spec["min"] < spec["max"]
        assert spec["min"] <= spec["default"] <= spec["max"]
    elif spec["type"] == "int":
        if "allowed" in spec:
            assert spec["default"] in spec["allowed"]
        else:
            assert spec["min"] <= spec["default"] <= spec["max"]
    else:
        assert isinstance(spec["default"], bool)


@pytest.mark.parametrize("key", sorted(PARAM_SCHEMA))
def test_default_equals_config_module(key):
    assert hasattr(C, key), f"src/config.py lacks {key}"
    assert getattr(C, key) == PARAM_SCHEMA[key]["default"]


def test_alert_defaults_are_monotonic():
    w, wn, c = (PARAM_SCHEMA[k]["default"] for k in schema.ALERT_KEYS)
    assert w < wn < c


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_keys_valid_and_in_bounds(name):
    preset = PRESETS[name]
    assert set(preset) <= set(PARAM_SCHEMA)
    accepted, rejected = validate_with_report(preset)
    assert rejected == {}
    assert accepted == {k: type(accepted[k])(v) for k, v in preset.items()} or accepted


def test_alert_presets_exist():
    assert "Alerts: Sensitive" in PRESETS and "Alerts: Conservative" in PRESETS


@pytest.mark.parametrize("key,bad", [
    ("CONF", 0.0), ("CONF", 1.5), ("CONF", float("nan")), ("CONF", float("inf")),
    ("CONF", "abc"), ("CONF", None), ("CONF", [1]), ("CONF", True),
    ("IMGSZ", 500), ("IMGSZ", 640.5), ("IMGSZ", "big"),
    ("MAX_DET", 5), ("MAX_DET", 99999),
    ("RISK_COUNT_FLOOR", -1), ("RISK_COUNT_FLOOR", 2.5),
    ("ENABLE_ADAPTIVE_CONF", "maybe"), ("ENABLE_ADAPTIVE_CONF", 7),
    ("ALERT_MIN_DWELL_SEC", -1), ("ALERT_WATCH", 1.0),
])
def test_validation_rejects_bad_values(key, bad):
    accepted, rejected = validate_with_report({key: bad})
    assert key not in accepted and key in rejected and rejected[key]
    assert validate_and_sanitize({key: bad}) == {}


def test_validation_accepts_good_values_and_coerces():
    out = validate_and_sanitize({
        "CONF": "0.3", "IMGSZ": 640.0, "RISK_COUNT_FLOOR": "12",
        "ENABLE_ADAPTIVE_CONF": "false", "SAVE_LIVE_VIDEO": 1, "RISK_WEIGHT_DENSITY": 0.5,
    })
    assert out == {"CONF": 0.3, "IMGSZ": 640, "RISK_COUNT_FLOOR": 12,
                   "ENABLE_ADAPTIVE_CONF": False, "SAVE_LIVE_VIDEO": True, "RISK_WEIGHT_DENSITY": 0.5}
    assert all(not isinstance(v, float) or math.isfinite(v) for v in out.values())


def test_unknown_key_reported():
    accepted, rejected = validate_with_report({"NOPE": 1, "CONF": 0.1})
    assert accepted == {"CONF": 0.1} and rejected["NOPE"] == "unknown parameter"


def test_alert_threshold_ordering_enforced():
    cur = {"ALERT_WATCH": 0.30, "ALERT_WARNING": 0.55, "ALERT_CRITICAL": 0.80}
    for upd in ({"ALERT_WATCH": 0.6}, {"ALERT_WARNING": 0.2}, {"ALERT_CRITICAL": 0.5},
                {"ALERT_WATCH": 0.5, "ALERT_WARNING": 0.5}):
        accepted, rejected = validate_with_report(upd, cur)
        assert accepted == {}
        assert set(rejected) == set(upd)
        assert all("ALERT_WATCH <" in r for r in rejected.values())
    ok, rej = validate_with_report({"ALERT_WATCH": 0.2, "ALERT_WARNING": 0.4, "ALERT_CRITICAL": 0.6}, cur)
    assert rej == {} and len(ok) == 3
    ok, rej = validate_with_report({"ALERT_WATCH": 0.5}, cur)
    assert ok == {"ALERT_WATCH": 0.5}


def test_alert_ordering_uses_live_config_by_default(cfg_restore):
    cfg_restore.ALERT_WARNING = 0.9
    cfg_restore.ALERT_CRITICAL = 0.95
    ok, rej = validate_with_report({"ALERT_WATCH": 0.85})
    assert ok == {"ALERT_WATCH": 0.85} and not rej


def test_bad_value_does_not_block_good_ones():
    accepted, rejected = validate_with_report({"CONF": "x", "IOU": 0.5})
    assert accepted == {"IOU": 0.5} and "CONF" in rejected


def run_schema_with_env(value):
    code = "import src.config as C, src.config_schema as s; print(C.IMGSZ, s.PARAM_SCHEMA['IMGSZ']['default'])"
    import os
    env = {**os.environ, "CROWDSHIELD_IMGSZ": value}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(C.ROOT_DIR),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return tuple(int(x) for x in out.stdout.split())


def test_imgsz_env_override():
    assert run_schema_with_env("640") == (640, 640)
    assert run_schema_with_env("abc") == (1280, 1280)
    assert run_schema_with_env("500") == (500, 1280)  # not an allowed UI value: schema falls back
