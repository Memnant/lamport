"""Rebuild fit inputs without access to evaluation, or evaluate a frozen calibration."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path

import probe
import records
import yaml
from collect import STEPS, check, digest
from lamport import _core, public

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = probe.MACHINE
PROFILE = ROOT / "machines" / f"{NAME}.yaml"
MODEL = "qwen3-0.6b-base"
CONFIG = ROOT / "models" / MODEL / "config.json"
ENV = "Windows x64, NVIDIA 573.24, llama.cpp b13708 Vulkan, F16 weights/KV, FA on"
REV = "24537ca4288effbfe2fb7377ab5d9f6ab4ea4435"
SOURCE = f"https://github.com/Memnant/lamport/blob/{REV}/experiments/rtx5070ti_laptop"


def save(path, obj):
    path.write_text(yaml.safe_dump(obj, width=160, sort_keys=False), encoding="utf-8", newline="\n")


def without(samples, omit=None):
    return [v for index, v in enumerate(samples) if index != omit]


def corpus(samples, split, date, path, omit=None):
    rows = []
    for (n, prompt), values in sorted(samples.items()):
        rows.append(
            {
                "id": f"5070ti-{split}-c{n}-i{prompt}",
                "source": {
                    "url": f"{SOURCE}/{split}.jsonl",
                    "kind": "open-benchmark",
                    "date": date,
                    "evidence": "raw-file",
                },
                "engine": "llama.cpp",
                "engine_version": "b13708",
                "model": MODEL,
                "machine": NAME,
                "tp": 1,
                "weight_format": "fp16",
                "kv_format": "fp16",
                "single_batch": True,
                "concurrency": n,
                "isl": prompt,
                "osl": STEPS,
                "metric": "tpot",
                "statistic": "median",
                "value": statistics.median(without(values, omit)),
                "unit": "s",
            }
        )
    save(path, {"points": rows})
    return public.load_corpus(path)


def stage(calib, point):
    cm = _core.CostModel(str(CONFIG), str(PROFILE), "{}", str(calib) if calib is not None else None)
    states = json.dumps({"contexts": [point.isl + point.osl / 2] * point.concurrency})
    placement = json.loads(cm.step(public._plan(point, "gddr"), states))
    check(placement["feasible"] and len(placement["stage_times"]) == 1, point.id)
    residence = placement["stage_times"][0]
    cycle = placement["cycle"]
    check(math.isclose(residence + placement["t_cpu"], cycle), "unexpected cycle")
    return residence, cycle


def build_measurements(train, date, path, temp, omit=None):
    recorded = json.loads((HERE / "probe.json").read_bytes())
    machine, kit, *_ = probe.derive(recorded)
    check(machine == PROFILE.read_text("utf-8"), "wrong machine for hardware samples")
    check(kit == (HERE / "bandwidth.yaml").read_text("ascii"), "bandwidth record mismatch")
    # A separately fitted tier precedes step overhead, as in the 4060 Laptop study.
    tmp = temp / "bandwidth.calib.yaml"
    tmp.write_text(_core.calibrate_fit(str(HERE / "bandwidth.yaml")), encoding="utf-8")
    points = corpus(train, "fit", date, temp / "fit.yaml", omit)
    data = yaml.safe_load(kit)
    data["environment"] = ENV
    data["steps"] = [
        dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=stage(tmp, p)[0])
        for p in points
    ]
    save(path, data)


def scores(points, cfg):
    return [stage(cfg, p)[1] / p.value - 1 for p in points]


def median_abs(xs):
    return statistics.median(abs(x) for x in xs)


def show(groups, points, calib):
    before, after = scores(points, None), scores(points, calib)
    print("C ISL observed_ms MAD_ms default_ms calibrated_ms signed_error")
    for p, a, b in zip(points, before, after, strict=True):
        ts = groups[p.concurrency, p.isl]
        mad = statistics.median(abs(v - p.value) for v in ts)
        print(
            f"{p.concurrency} {p.isl} {p.value * 1000:.5f} {mad * 1000:.5f} "
            f"{(a + 1) * p.value * 1000:.5f} {(b + 1) * p.value * 1000:.5f} {b:+.4%}"
        )
    print(f"median absolute error {median_abs(before):.5%} -> {median_abs(after):.5%}")
    print(f"worst absolute error {max(map(abs, before)):.5%} -> {max(map(abs, after)):.5%}")


def load(split):
    data, timeline = records.read(HERE / f"{split}.jsonl", split)
    print(
        f"{split} launches {len(timeline)}, {len(data)} shapes, "
        f"{timeline[0][0][0]} to {timeline[-1][-1][0]}"
    )
    return data, timeline[0][0][0].date().isoformat()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "heldout", "sensitivity"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    calibration = args.out / f"{NAME}.calib.yaml"
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        if args.mode == "fit":
            train, date = load("fit")
            build_measurements(train, date, args.out / "measurements.yaml", temp)
            return
        # Never use any test point as a training observation. Only allow a
        # previously frozen calibration to evaluate the official predictions.
        check(calibration.is_file(), "fit and freeze before testing")
        frozen = json.loads((HERE / "freeze.json").read_bytes())
        for item in (args.out / "measurements.yaml", calibration, HERE / "fit.jsonl", PROFILE):
            check(digest(item) == frozen[item.name], f"wrong frozen file: {item.name}")
        test, dtest = load("heldout")
        points = corpus(test, "heldout", dtest, args.out / "heldout.yaml")
        show(test, points, calibration)
        if args.mode == "sensitivity":
            train, dtrain = load("fit")
            trial, cfg = temp / "subset.yaml", temp / "subset.calib.yaml"
            # The two series have different lengths. Withhold one launch
            # on ONE side at a time and leave the other series intact.
            for i in range(len(next(iter(train.values())))):
                build_measurements(train, dtrain, trial, temp, omit=i)
                cfg.write_text(_core.calibrate_fit(str(trial)), encoding="utf-8")
                print(f"omit fit {i + 1}  {median_abs(scores(points, cfg)):.5%}")
            for i in range(len(next(iter(test.values())))):
                sub = corpus(test, "heldout", dtest, temp / "subset-test.yaml", omit=i)
                print(f"omit heldout {i + 1}  {median_abs(scores(sub, calibration)):.5%}")


if __name__ == "__main__":
    main()
