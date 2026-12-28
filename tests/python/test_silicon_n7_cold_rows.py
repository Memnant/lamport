"""Check whole-bank residency, wiring, transfer order and the unpruned Challenge 8 grid."""

from __future__ import annotations

import importlib.util
import json
import math
import runpy
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/cold_rows"
MODEL = ROOT / "models/llama-3.1-70b/config.json"
PRICES = ROOT / "silicon/n7-cold-rows.yaml"
_spec = importlib.util.spec_from_file_location("cold_rows", EXP / "layout.py")
assert _spec is not None and _spec.loader is not None
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)
REQ = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
STATE = json.dumps({"contexts": [4096.0] * 32})
PEAK = 54 * 32 * 64 * 2 * 1.05e9


def test_inventory() -> None:
    config = json.loads(MODEL.read_bytes())
    h = config["hidden_size"]
    assert (h, config["intermediate_size"], config["num_hidden_layers"]) == (8192, 28672, L.LAYERS)
    assert (config["num_attention_heads"], config["num_key_value_heads"]) == (64, 8)
    assert not config["tie_word_embeddings"]
    assert not config["attention_bias"] and not config["mlp_bias"]
    assert config["vocab_size"] // 4 * h // L.PAGE == L.VOC
    assert (h * (2 * h + 2048 + 3 * 28672) // 4) // 4096 == L.WEIGHTS
    assert (L.META, L.KV, L.SCALES) == (4 + 4 + 3 + 8 + 14 + 8, 16384, 32)
    assert L.END == 5620244 + 32 * 80
    assert L.COMMON - L.COLD == 55628
    assert divmod(L.TAIL, 57) == (97475, 9) and L.COLD - L.TAIL == 32 * 80
    assert L.LIMIT - L.END == 24300
    assert L.COLD + L.SCALES < L.COMMON < L.END
    assert L.END + 2 * (L.VOC - L.SCALES) > L.LIMIT  # two BF16 vocab tables fail
    assert L.COMMON == 57 * 27 * 3 * 1216 and len(L.LONG) == 9


def test_bank_and_via_footprints() -> None:
    # One band has six rows on each side of the via field. The three
    # bands are repeated on all planes. Count both halves of every pair.
    banks = set()
    for channel in range(L.PORTS):
        port, band = divmod(channel, 3)
        depth = L.boundary(port + 1) - L.boundary(port)
        assert depth == 27 + (channel in L.LONG)
        sides = []
        for pair in range(depth):
            for half in range(2):
                stripe, x, y = L.bank(channel, pair, half)
                assert stripe == band and x % 2 == half
                banks.add((stripe, x, y))
                sides.append(y // 6)
        assert len(set(sides[:28])) == len(set(sides[28:])) == 1
        assert sides[0] != sides[-1]
    assert banks == set(product(range(3), range(86), range(12)))
    assert 124 * 273 >= 36e6 * 2.5 / 2048 / 1.30
    assert L.SIDE >= 86 * 124 and L.SIDE >= 19 * 93 * 6
    assert L.SIDE >= 3 * (12 * 273 + 45 * 6)
    signals = 1024 + 128
    assert 93 * 45 >= 4096 >= 2 * signals + (signals // 4) * 6 == 4032
    assert 13 * 4096 / (13 * 64 + 100) > 56  # even the smaller group, at full occupancy


def test_signal_group_remap() -> None:
    # Assign the ith signal to the ith surviving site. No selection
    # outside the three adjacent positions. No statement about rail faults.
    for failures in range(4):
        for bad in combinations(range(6), failures):
            wires = [i for i in range(6) if i not in bad][:4]
            assert (len(wires) == 4) == (failures <= 2)
            if len(wires) == 4:
                assert all(i <= wire <= i + 2 for i, wire in enumerate(wires))


def test_permutation_and_worst_kv_window() -> None:
    # Entire periods at both ends of both address spaces. layout.py
    # --all separately checks every page, including unallocated space.
    for lo, hi in ((0, L.COMMON), (L.COMMON, L.LIMIT)):
        for start in (lo, hi - 5000):
            for p in range(start, start + 5000):
                assert L.number(L.locate(p)) == p
    for bad in (-1, L.LIMIT):
        with pytest.raises(IndexError):
            L.locate(bad)
    with pytest.raises(IndexError):
        L.number(L.Slot(0, 0, 1216, 0))
    with pytest.raises(IndexError):
        L.number(L.Slot(0, 0, 0, 27))

    def peak(start: int) -> int:
        counts = Counter(L.locate(p).channel for p in range(start, start + L.KV))
        return max(counts.values())

    assert peak(0) == math.ceil(L.KV / L.PORTS) == 288
    assert peak(L.END - L.KV) == 1086  # deliberately place KV into the narrow suffix
    for layer in range(80):
        for start in (layer * L.KV + 8192 - 32, (layer + 1) * L.KV - 32, L.TAIL + 32 * layer):
            assert len({L.locate(p).channel for p in range(start, start + 32)}) == 32


def test_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "layout", L)
    t = runpy.run_path(str(EXP / "timing.py"))
    timing = t["Timing"]
    # First 54 panels, one transfer each. No contention. Wait 164 ns,
    # stream 64 cycles and drain the router and panels.
    # Cover all starting ports and all tile widths. Each band issues
    # consecutive columns after a cyclic shift, with at most one handoff.
    for start, width in product(range(57), range(1, 55)):
        dest = [t["panel"](start, width, i) for i in range(width)]
        assert sorted(dest) == list(range(width))
        assert sum(k % 3 != (start + i) % 3 for i, k in enumerate(dest)) <= 1
        assert all(pos // 3 == i // 3 for i, pos in enumerate(dest))
    fast = timing()
    assert fast.projection(0, 1, 54, False) == (math.ceil(164 * 1.05) + 64 + 7 + 31 + 63) * 20
    assert 9.54 < fast.ms() < 10 < timing(slots=2).ms()


def test_scratch() -> None:
    usable = 8 * (2**20) * 19 // 20
    common = 2 * 32 * 8192 * 2 + L.META * L.PAGE
    fifo = 57 * 4 * 4096
    shift = 7 * 57 * 64
    accumulators = 2 * 54 * 32 * 64 * 4
    logits = 32 * 32064 * 2
    mlp = 2 * 32 * 7168 * 2
    projection = common + fifo + shift + accumulators + max(mlp, 2 * logits)
    # Two 2 MiB KV chunks, query and result, two FP32 score blocks,
    # streaming softmax state for one head group, and both tail updates.
    attention = (
        common
        + 2 * 512 * 4096
        + 2 * 32 * 2048 * 2
        + 2 * 32 * 8 * 256 * 4
        + 32 * 8 * 130 * 4
        + 2 * 32 * 4096
    )
    assert max(projection, attention) < usable < 4 * logits
    # Bandwidth envelope only. No promise that arbitrary bank conflicts resolve.
    assert 57 * 64 + max(4000, 54 * 64 * 1.05) < 8000 < 128 * 64 * 1.05
    assert 57 * 64 + 51 * 64 * 1.05 > 6000


def test_price_and_power() -> None:
    m = machine.load(EXP / "machine.yaml").data
    book = load_silicon(PRICES)
    planes, priced_bytes = book.stacked_layers(m)
    bank_bytes = 1280 * 2048
    installed = 2 * L.PAIRS * bank_bytes
    assert planes == 3 and installed <= priced_bytes < installed + bank_bytes
    assert book.area_mm2(m) == pytest.approx(
        dict(
            fixed=2 * (800 / 16 - 45.43),
            sram=8 * 2**20 * 0.274 / 1e6,
            compute=PEAK * 318.84 / 1e15,
            memory_interface=2 * 10.04,
            links=13 * 0.63,
        )
    )
    area = sum(book.area_mm2(m).values())
    assert (L.side_um() / 1000) ** 2 < area < (10.668) ** 2
    assert priced_bytes == pytest.approx(installed * area / (L.side_um() / 1000) ** 2)
    assert book.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert book.power_w(m) == pytest.approx(
        15.65 + PEAK * 0.204e-12 + 8e-3 * (8000 * 0.219 + 3192 * 0.77 + 163.2 * 6.88)
    )
    sites, dollars = L.cost(area)
    assert sites == book.bonded_sites(area) == 500
    assert book.bonded_sites(10.668**2) == 499
    assert book.cost(m) == pytest.approx(dollars)
    for alt in (L.side_um(1.25), L.side_um(vias=6912)):
        assert L.cost((alt / 1000) ** 2)[1] > dollars


def _core_for(m: dict[str, Any]) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))


def _best(m: dict[str, Any]) -> dict[str, Any]:
    return dict(
        json.loads(_core_for(m).search(REQ, STATE, m["device_count"], [1], "engine"))["best"]
    )


def test_machine_and_all_grid_points() -> None:
    stock = machine.load(ROOT / "machines/fractile-like.yaml").data
    m = machine.load(EXP / "machine.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 4,
        "tier.sram.capacity_bytes": 8 * 2**20,
        "tier.sram.read_bytes_per_s": 8e12,
        "tier.stacked_dram.capacity_bytes": L.PAIRS * 2 * 2048 * 1280 * 3,
        "tier.stacked_dram.read_bytes_per_s": 57 * 56e9,
        "level.card.bytes_per_s": 12 * 12.6e9,
        "level.node.bytes_per_s": 12e9,
        "peak.bf16": PEAK,
    }.items():
        stock = sizing.vary(stock, key, value)
    (uplink,) = [p for p in stock["device"]["paths"] if p["id"] == "host_link"]
    uplink.update(read_bytes_per_s=12e9, write_bytes_per_s=12e9)
    del stock["device"]["compute"]["peak_flops_per_s"]["fp8"]
    for key in ("source", "name", "description"):
        stock[key] = m[key]
    assert m == stock
    grid = json.loads((EXP / "sizing.json").read_bytes())
    book = load_silicon(PRICES)
    assert grid["prices_sha256"] == book.sha256
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [3 * j * 64 * 64 * 2 * 1.05e9 for j in range(7, 12)]]
    (target,) = grid["results"]
    choices = []
    for devices, peak in product(*grid["grids"]):
        d = sizing.vary(m, "level.card.devices", int(devices))
        d = sizing.vary(d, "peak.bf16", peak)
        step = _best(d)["step"]
        assert book.excluded(d) is None and step["realisable_engine"] and step["feasible"]
        if step["tpot"] <= 0.010:
            choices.append((book.cost(d), step["tpot"], devices, peak))
    winner = target["best"]
    assert target["tpot_target_s"] == 0.010 and winner["values"] == [4, PEAK]
    assert min(choices) == pytest.approx((winner["cost"], winner["tpot_s"], 4, PEAK))


def test_stack_only_and_derating() -> None:
    m = machine.load(EXP / "machine.yaml").data
    best = _best(m)
    plan = best["plan"]
    assert (plan["tp"], plan["pp"], plan["dp"], plan["groups_in_flight"]) == (4, 1, 1, 1)
    assert best["step"]["capacity_used"]["host"] == 0
    plan.update(default_placement={"stacked_dram": 1.0}, placement={}, layer_placement={})
    step = json.loads(_core_for(m).step(json.dumps(plan), STATE, False))
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"] == {"stacked_dram": 23008116736, "sram": 0, "host": 0}
    assert step["tpot"] == pytest.approx(best["step"]["tpot"])
    for rate in (0.95, 0.94):
        trial = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 3192e9 * rate)
        trial = sizing.vary(trial, "level.card.bytes_per_s", 151.2e9 * rate)
        trial = sizing.vary(trial, "peak.bf16", PEAK * rate)
        assert (_best(trial)["step"]["tpot"] <= 0.010) == (rate == 0.95)
