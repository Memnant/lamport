"""Offline replay checks. Run from this directory with the project environment."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
from capture import ORDER, ROOT, training
from corpus import build
from diagnostics import cell
from prefix import counters
from replay import TRAINING_REV, check_arm, check_setup, lines, load, pair, verify


@pytest.fixture(scope="module")
def data():
    return lines(ROOT / "observations.jsonl")


@pytest.fixture(scope="module")
def plan():
    return check_setup()


def test_score(data, plan):
    result = verify(data, plan)
    assert result == load("ab.json")
    assert not result["comparison"]["warnings"]
    assert result["baseline"]["launch"]["args"] != result["plan"]["launch"]["args"]


@pytest.mark.parametrize("index", range(5))
def test_denominator(data, plan, index):
    d, p = data[index * 2 : index * 2 + 2]
    ab, _ = pair([d, p], plan, index)
    if ORDER[index] == "PD":
        d, p = p, d
    assert d["arm"] == "D"
    assert p["arm"] == ("D" if ORDER[index] == "DD" else "P")
    for row, kind in [(d, "baseline"), (p, "plan")]:
        assert ab[kind]["launch"]["args"] == row["args"]
        assert ab[kind]["summary"] == row["stock"]["client"]["summary"]


def tamper(row, case):
    first = row["phases"][0]
    if case == "arm":
        row["arm"] = "P"
    elif case == "clock":
        first["times"][0][1] = first["times"][0][0] - 1
    elif case == "early_stop":
        row["stock"]["times"][0][-1] -= 1
    elif case == "missing":
        first["times"].pop()
    elif case == "summary":
        first["summary"]["output_tok_s"] *= 2
    elif case == "seed":
        first["seed"] += 1
    elif case == "digest":
        first["prompts_sha256"] = "0" * 64
    elif case == "histogram":
        first["server"]["request_prefill_time_seconds_count"] -= 1
    elif case == "missing_detail":
        row["phases"][1]["cached"] = [None] * 64
    elif case == "wrong_cap":
        row["args"] += ["--max-num-seqs", "8"]
    elif case == "cache_control":
        first["cached"][0] = 16
    else:
        raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "arm",
        "clock",
        "early_stop",
        "missing",
        "summary",
        "seed",
        "digest",
        "histogram",
        "missing_detail",
        "wrong_cap",
        "cache_control",
    ],
)
def test_reject_changed_observation(data, plan, case):
    row = copy.deepcopy(data[0])
    tamper(row, case)
    with pytest.raises(ValueError):
        check_arm(row, plan, 0, 0)


def test_no_missing_block(data, plan):
    with pytest.raises(ValueError, match="all launches"):
        verify(data[:-2], plan)


def test_extra_lookups_are_separate(data):
    row = data[0]
    control = cell(row, row["phases"][0])
    assert control["hits"] == control["cached"] == 0
    r = cell(row, row["phases"][1])
    assert r["cached"] == 64 * 992
    assert r["hits"] > r["cached"] and r["queries"] > r["prompt_total"]
    changed = copy.deepcopy(row["phases"][1])
    changed["cached"][0] = None
    assert cell(row, changed)["cached"] is None


def test_training_integrity():
    inputs = lines(ROOT / "training.jsonl")
    assert len(inputs) == len(training())
    inputs[0]["client"]["records"][0]["generated"] = 0
    with pytest.raises(ValueError):
        build(inputs, TRAINING_REV, "2026-12-27")


def test_wait_for_stable_histograms(data):
    final = data[0]["phases"][0]["server"]
    before = dict.fromkeys(final, 0.0)
    lag = {**final, "request_prefill_time_seconds_count": 63.0}
    with patch("prefix.sample", side_effect=[lag, final, final]) as get, patch("prefix.time.sleep"):
        assert counters(0, before, 64)[1] == final
        assert get.call_count == 3


def test_missing_counter(data):
    final = data[0]["phases"][0]["server"]
    bad = dict.fromkeys(final, 0.0)
    bad.pop("prefix_cache_hits_total")
    with pytest.raises(ValueError, match="missing initial counter"):
        counters(0, bad, 64)


def test_stock_cli_recheck():
    from lamport import bench

    primary = load("ab.json")
    cli = load("cli.json")
    assert cli["requests_from"] == {"prompt_tokens": 3968, "output_tokens": 128}
    for arm in ("baseline", "plan"):
        measured = cli[arm]
        for key in ("launch", "model", "concurrency", "seed", "warmup"):
            assert measured[key] == primary[arm][key]
        records = [bench.Record(**r) for r in measured["records"]]
        assert len(records) == 80
        assert all(r.ok and r.generated == r.output_tokens == 128 for r in records)
        assert all(r.prompt_tokens == 3968 and r.start_s <= r.first_s <= r.end_s for r in records)
        assert bench.summarise(records) == measured["summary"]
    assert bench.compare(cli["baseline"], cli["plan"]) == cli["comparison"]
