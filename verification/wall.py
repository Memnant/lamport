"""Optional diagnostic. Compare _wall inputs and outputs on two native builds."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import pytest

if not __debug__ or len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python -I -B wall.py NEW-OUTPUT.json (from a built source tree)"
    )
source = Path.cwd()
sys.path.insert(0, str(source / "python"))
_core = import_module("lamport._core")
disagg = import_module("lamport.disagg")

assert Path(_core.__file__).resolve().parent == source / "python" / "lamport"
print("Python", sys.version.split()[0])
original_wall = disagg._wall
stats = {}
current = None


class Trace:
    def __init__(self, cm):
        self.cm = cm

    def step(self, *args):
        output = self.cm.step(*args)
        data = stats[current]
        data["calls"] += 1
        for label, text in zip(("plan", "state", "step"), (*args, output), strict=True):
            raw = text.encode()
            data[label].update(len(raw).to_bytes(8, "little"))
            data[label].update(raw)
            if label == "step":
                data["bytes"] += len(raw)
        return output


def observe(cm, plan, state):
    # Forward the same arguments and use the unmodified decoder and return value.
    return original_wall(Trace(cm), plan, state)


class TestIds:
    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        global current
        current = item.nodeid
        if current in stats:
            raise ValueError("duplicate case")
        stats[current] = {
            "calls": 0,
            "bytes": 0,
            **{k: hashlib.sha256() for k in ("plan", "state", "step")},
        }


disagg._wall = observe
rc = pytest.main(
    [
        "-n",
        "0",
        "-p",
        "no:cacheprovider",
        "-q",
        "tests/python/test_cache_tiers.py",
        "tests/python/test_prefix.py",
        "tests/python/test_residency.py::test_the_mix_is_sized_as_a_whole",
    ],
    plugins=[TestIds()],
)
if rc != 0:
    raise SystemExit(rc)
assert len(stats) == 27
assert all(
    next(v for k, v in stats.items() if k.endswith("::" + name))["calls"] > 0
    for name in (
        "test_the_mix_is_sized_as_a_whole",
        "test_prefill_scales_with_the_hit_rate",
        "test_more_free_kv_keeps_more_prefixes",
        "test_a_plan_whose_kv_is_in_that_tier_adds_nothing",
        "test_a_lower_tier_holds_more_and_hits_more",
    )
)
for data in stats.values():
    for k in ("plan", "state", "step"):
        data[k] = data[k].hexdigest()
print(
    "wall calls",
    sum(v["calls"] for v in stats.values()),
    "bytes",
    sum(v["bytes"] for v in stats.values()),
)
with Path(sys.argv[1]).open("x", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, sort_keys=True)
    f.write("\n")
