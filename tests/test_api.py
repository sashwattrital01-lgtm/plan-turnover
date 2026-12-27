"""Tests for the engine catalog() and analyze(params) public service contract."""

from __future__ import annotations

import json
import math

import pytest

import engine


def _assert_finite_json_safe(obj):
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
        return
    if isinstance(obj, list):
        for item in obj:
            _assert_finite_json_safe(item)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_finite_json_safe(v)
        return
    raise AssertionError(f"Unsupported non-JSON-safe type: {type(obj)}")


def test_catalog_contract():
    cat = engine.catalog()
    required_keys = {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    assert required_keys.issubset(cat.keys())
    for k in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(cat[k], str) and cat[k]
    assert cat["source_url"].startswith("https://www.cms.gov/")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert all(isinstance(m, str) for m in cat["methods"])

    controls = cat["controls"]
    assert 3 <= len(controls) <= 6
    keys = {c["key"] for c in controls}
    assert {"release", "risk_cutoff", "review_count"}.issubset(keys)
    for c in controls:
        assert {"key", "label", "type", "default"}.issubset(c.keys())
        if c["type"] == "select":
            assert isinstance(c["options"], list) and len(c["options"]) >= 2
            vals = {o["value"] for o in c["options"]}
            assert isinstance(c["default"], str) and c["default"] in vals
        elif c["type"] == "range":
            assert c["min"] <= c["default"] <= c["max"]
            assert c["step"] > 0
    _assert_finite_json_safe(cat)
    json.dumps(cat, allow_nan=False)


def test_analyze_default_contract_and_determinism():
    res1 = engine.analyze({})
    res2 = engine.analyze(None)
    assert res1 == res2

    assert set(res1.keys()) == {"metrics", "chart", "rows", "note", "extra"}
    _assert_finite_json_safe(res1)
    json.dumps(res1, allow_nan=False)

    # Exactly four KPI metrics
    metrics = res1["metrics"]
    assert len(metrics) == 4
    for m in metrics:
        assert set(m.keys()) == {"label", "value", "unit", "detail"}
        assert isinstance(m["label"], str)
        assert m["value"] is None or isinstance(m["value"], (int, float))
        assert isinstance(m["unit"], str)
        assert isinstance(m["detail"], str)

    # Chart shape
    chart = res1["chart"]
    assert set(chart.keys()) == {"title", "unit", "a", "b", "points"}
    assert 12 <= len(chart["points"]) <= 500
    for pt in chart["points"]:
        assert {"x", "a", "b"}.issubset(pt.keys())
        assert isinstance(pt["x"], str)

    # Rows are flat dicts with consistent human-readable keys and primitives only
    rows = res1["rows"]
    assert len(rows) == 25
    expected_cols = set(rows[0].keys())
    for row in rows:
        assert set(row.keys()) == expected_cols
        for v in row.values():
            assert v is None or isinstance(v, (str, int, float, bool))

    # Note names exclusions and units
    note = res1["note"]
    assert isinstance(note, str)
    assert "D03" in note and "Star" in note and "pp" in note
    assert "<" not in note and ">" not in note


def test_controls_change_outcomes_and_yearly_history_view():
    r_2027 = engine.analyze({"release": "2027", "risk_cutoff": 20, "review_count": 25})
    r_2024 = engine.analyze({"release": "2024", "risk_cutoff": 20, "review_count": 25})
    assert r_2027["metrics"][0]["value"] != r_2024["metrics"][0]["value"]

    r_cut_low = engine.analyze({"release": "2027", "risk_cutoff": 10, "review_count": 25})
    r_cut_high = engine.analyze({"release": "2027", "risk_cutoff": 35, "review_count": 25})
    assert r_cut_low["metrics"][2]["value"] != r_cut_high["metrics"][2]["value"]
    assert (
        r_cut_low["extra"]["review_summary"]["ridge_flagged_count"]
        > r_cut_high["extra"]["review_summary"]["ridge_flagged_count"]
    )

    r_rev10 = engine.analyze({"release": "2027", "review_count": 10})
    r_rev50 = engine.analyze({"release": "2027", "review_count": 50})
    assert len(r_rev10["rows"]) == 10
    assert len(r_rev50["rows"]) == 50

    r_hist = engine.analyze({"release": "2027", "view": "yearly_history"})
    assert r_hist["chart"]["unit"] == "pp"
    assert len(r_hist["chart"]["points"]) == 9
    assert len(r_hist["rows"]) == 13
    _assert_finite_json_safe(r_hist)


def test_invalid_params_and_empty_slice():
    with pytest.raises(ValueError, match="release"):
        engine.analyze({"release": "2010"})
    with pytest.raises(ValueError, match="release"):
        engine.analyze({"release": 2027})
    with pytest.raises(ValueError, match="risk_cutoff"):
        engine.analyze({"risk_cutoff": 99})
    with pytest.raises(ValueError, match="risk_cutoff"):
        engine.analyze({"risk_cutoff": float("nan")})
    with pytest.raises(ValueError, match="risk_cutoff"):
        engine.analyze({"risk_cutoff": True})
    with pytest.raises(ValueError, match="review_count"):
        engine.analyze({"review_count": 200})
    with pytest.raises(ValueError, match="review_count"):
        engine.analyze({"review_count": 12.5})
    with pytest.raises(ValueError, match="org_type"):
        engine.analyze({"org_type": "PDP"})
    with pytest.raises(ValueError, match="view"):
        engine.analyze({"view": "bogus"})
    with pytest.raises(ValueError, match="dict"):
        engine.analyze(["not", "a", "dict"])  # type: ignore[arg-type]

    # Demo contracts have no matched lag-1 observed pair in SY2027 -> clean empty result
    empty = engine.analyze({"release": "2027", "org_type": "Demo"})
    assert empty["metrics"][0]["value"] is None
    assert empty["metrics"][1]["value"] is None
    assert empty["metrics"][2]["value"] is None
    assert empty["metrics"][3]["value"] is not None  # release-level coverage still defined
    assert empty["rows"] == []
    assert empty["chart"]["points"] == []
    assert "No matched" in empty["note"]
