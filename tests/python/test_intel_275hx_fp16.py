"""Offline replay and resident FP16 capacity checks for the Core Ultra 9 275HX GPU."""

import json
import subprocess
import sys
from pathlib import Path

from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines/intel-275hx-fp16-1.yaml"
REPLAY = ROOT / "experiments/intel_275hx_fp16/replay.py"
BUDGET = 2 * 1024**3


def test_intel_275hx_replays_offline() -> None:
    report = machine.check(MACHINE)
    assert report.ok and not report.unsourced
    data = report.machine.data
    assert data["device_count"] == 1
    assert not data["capabilities"]["decode_from_host"]
    assert "fp16" in data["device"]["compute"]["peak_flops_per_s"]
    (tier,) = data["device"]["tiers"]
    assert tier["name"] == "shared" and tier["kind"] == "ddr"
    assert tier["capacity_bytes"] == BUDGET
    assert "fp16" in tier["kv_formats"]
    assert {"weights", "kv", "scratch"} <= set(tier["uses"])
    subprocess.run([sys.executable, str(REPLAY)], cwd=ROOT, check=True)


def test_qwen3_fp16_resident_boundary() -> None:
    config = ROOT / "models/qwen3-0.6b-base/config.json"
    model = _core.CostModel(str(config), str(MACHINE))
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "fp16",
            "kv_format": "fp16",
            "act_format": "fp16",
            "compute_format": "fp16",
        }
    )

    def step(context: int) -> tuple[float, bool]:
        result = json.loads(model.step(plan, json.dumps({"contexts": [context]})))
        assert result["capacity_limit"] == {"shared": BUDGET}
        return result["capacity_used"]["shared"], result["feasible"]

    # 28 layers, K and V, eight KV heads, width 128, two bytes per FP16 element.
    kv_per_token = 28 * 2 * 8 * 128 * 2
    short, short_fits = step(1024)
    long, long_fits = step(2048)
    assert short_fits and long_fits
    assert 0 < short < long <= BUDGET
    assert long - short == 1024 * kv_per_token

    # Use the planner's resident footprint so this test is independent of weight accounting.
    last = 2048 + int((BUDGET - long) // kv_per_token)
    inside, fits = step(last)
    outside, over_fits = step(last + 1)
    assert inside <= BUDGET < outside
    assert outside - inside == kv_per_token
    assert fits and not over_fits
