"""CPU-only checks. Compare every point through the official scoring path."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from lamport import _core, machine, public

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import observe  # noqa: E402
import records  # noqa: E402
import replay  # noqa: E402

TEST = HERE / "heldout.yaml"
CAL = HERE / f"{replay.NAME}.calib.yaml"


def raw(split):
    return [json.loads(line) for line in (HERE / f"{split}.jsonl").read_bytes().splitlines()]


def test_pilot_remains_excluded():
    pilot = json.loads((HERE / "pilot.json").read_bytes())
    records.inspect_capture(pilot)
    assert pilot["meta"]["status"] == "incomplete"
    assert pilot["meta"]["returncode"] == 0
    values = [collect.number_record(s) for s in pilot["stdout"].encode().splitlines() if s]
    assert [(x["pl"], x["pp"], x["tg"]) for x in values] == [(3, 32, 64), (3, 256, 64)]
    assert all(3 not in cs and 256 not in ps for cs, ps in collect.GRID.values())
    assert hashlib.sha256(pilot["stdout"].encode()).hexdigest() == pilot["meta"]["raw_sha256"]
    with patch.dict(collect.GRID, pilot=((3,), (256,))):
        assert collect.evidence(pilot["engine"].encode(), "pilot") == pilot["engine"].encode()


def test_both_axes_unseen_and_one_statistic_per_process():
    groups = {}
    for split, blocks, shapes in [("fit", 9, 9), ("heldout", 8, 8)]:
        data, timeline = records.read(HERE / f"{split}.jsonl", split)
        assert len(timeline) == blocks and len(data) == shapes
        groups[split] = data
        controls = raw(split)
        # Unit oracle independent of measurements() and of token throughput.
        for (n, p), times in data.items():
            assert len(times) == blocks
            for block, t in zip(controls, times, strict=True):
                rows = [json.loads(line) for line in block["stdout"].splitlines() if line.strip()]
                [obs] = [r for r in rows if (r["pl"], r["pp"]) == (n, p)]
                assert obs["tg"] == 64 and obs["t_tg"] / 64 == t
    for axis in range(2):
        assert {k[axis] for k in groups["fit"]}.isdisjoint(k[axis] for k in groups["heldout"])
    points = public.load_corpus(TEST)
    assert len(points) == 8
    for point in points:
        assert point.value == statistics.median(groups["heldout"][point.concurrency, point.isl])


@pytest.mark.parametrize(
    "kind", ["stamp", "time", "overlap", "dll", "embedding", "weight", "hot", "order"]
)
def test_reject_corrupt_series(kind, tmp_path):
    rows = raw("fit")
    sample = rows[0]
    if kind == "stamp":
        sample["meta"]["started_utc"] = sample["meta"]["started_utc"].split("+")[0]
    if kind == "time":
        sample["meta"]["started_utc"] = "2026-12-28T01:00:00+00:00"
    if kind == "overlap":
        sample["meta"]["finished_utc"] = rows[1]["meta"]["finished_utc"]
    if kind == "dll":
        sample["meta"]["installed_sha256"]["ggml.dll"] = "0" * 64
    if kind == "embedding":
        sample["engine"] = sample["engine"].replace("296.75", "308.25")
    if kind == "weight":
        sample["engine"] = sample["engine"].replace("197 tensors", "196 tensors")
    if kind == "hot":
        lines = sample["sensors"].splitlines()
        fields = lines[1].split(",")
        fields[1] = "78"
        lines[1] = ",".join(fields)
        sample["sensors"] = "\n".join(lines) + "\n"
    if kind == "order":
        rows[1] = copy.deepcopy(sample)
    if kind in ("embedding", "weight"):
        sample["meta"]["log_sha256"] = hashlib.sha256(sample["engine"].encode()).hexdigest()
    damaged = tmp_path / "bad.jsonl"
    damaged.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="ascii")
    with pytest.raises(ValueError):
        records.read(damaged, "fit")


def test_fit_does_not_open_evaluation(tmp_path, monkeypatch):
    real = Path.read_text

    def forbid(file, *args, **kwargs):
        assert "heldout" not in file.name
        return real(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", forbid)
    monkeypatch.setattr(sys, "argv", ["replay.py", "fit", str(tmp_path)])
    replay.main()
    assert (tmp_path / "measurements.yaml").read_bytes() == (
        HERE / "measurements.yaml"
    ).read_bytes()


def test_reject_modified_calibration_before_scoring(tmp_path, monkeypatch):
    (tmp_path / "measurements.yaml").write_bytes((HERE / "measurements.yaml").read_bytes())
    (tmp_path / CAL.name).write_bytes(CAL.read_bytes() + b" ")
    monkeypatch.setattr(sys, "argv", ["replay.py", "heldout", str(tmp_path)])
    with (
        patch.object(replay, "load", side_effect=AssertionError("test data opened too early")),
        pytest.raises(ValueError, match="wrong frozen file"),
    ):
        replay.main()


def test_all_pins_and_unmodified_official_predictor(tmp_path):
    pins = json.loads((HERE / "freeze.json").read_bytes())
    assert len(pins) == 10
    for name, sha in pins.items():
        target = replay.PROFILE if name == replay.PROFILE.name else HERE / name
        assert collect.digest(target) == sha
    assert collect.digest(CAL) == pins[CAL.name]
    version = _core.calibrate_fit(str(HERE / "measurements.yaml"))
    # The serialization uses LF on the recorded Linux build.
    assert version == CAL.read_text("utf-8")
    target = HERE.parent / "hackathon/score.py"
    spec = importlib.util.spec_from_file_location("challenge_score", target)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    base = machine.load(replay.PROFILE).data
    assert score.calibration(CAL, TEST) == 0
    for cfg in (None, CAL):
        scorer = score._FilePredictor(base, cfg, replay.NAME)
        for p in public.load_corpus(TEST):
            assert replay.stage(cfg, p)[1] == pytest.approx(
                scorer.predict(p, np.zeros(0)), rel=1e-12
            )
    observations, date = replay.load("heldout")
    rebuilt = tmp_path / TEST.name
    replay.corpus(observations, "heldout", date, rebuilt)
    assert rebuilt.read_bytes() == TEST.read_bytes()


def test_launch_conditions():
    assert observe.start_allowed((None, 60, 7168, 15))
    for sample in [(None, 61, 7168, 15), (None, 60, 7167, 15), (None, 60, 7168, 16)]:
        assert not observe.start_allowed(sample)
