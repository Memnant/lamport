"""Replay the measured profile and held-out checks without a GPU or OpenCL."""

import argparse
import hashlib
import json
import math
from statistics import median

import yaml
from protocol import BLOCKS, CHUNK, HERE, PROJECTIONS, REPEATS, SEEDS, WARM, cases, order

ROOT = HERE.parents[1]
MACHINE = ROOT / "machines/intel-275hx-fp16-1.yaml"
TRAIN = ("decode", "prefill", "attention")
DDR_LIMIT = 2 * 64 // 8 * 6400 * 1_000_000


def require(condition, why):
    if not condition:
        raise ValueError(why)


def unique(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON key")
    return result


def read_raw(session):
    record = json.loads((HERE / f"run-{session}.json").read_bytes(), object_pairs_hook=unique)
    require(record["session"] == session and record["seed"] == SEEDS[session], "session or seed")
    for file in ("capture.py", "kernels.cl", "protocol.py"):
        # Git checkouts can have different line endings.
        raw = (HERE / file).read_text("utf-8").encode()
        require(hashlib.sha256(raw).hexdigest() == record["sources"][file], f"changed {file}")
    host = record["host"]
    require("275HX" in host["cpu"], "wrong CPU")
    dimms = host["memory"]
    require(
        len(dimms) == 2
        and all(
            m["ConfiguredClockSpeed"] == 6400
            and m["Capacity"] == 16 << 30
            and m["DataWidth"] == 64
            and m["SMBIOSMemoryType"] == 34
            for m in dimms
        ),
        "memory configuration",
    )
    dev = record["device"]
    require(dev["vendor_id"] == 0x8086 and dev["device_id"] == "0x7d67", "unexpected GPU")
    require(dev["max_clock_frequency"] == 1900, "compare maximum clock with Intel ARK")
    require(record["context_devices"] == 1 and dev["host_unified_memory"] == 1, "context")
    require(dev["half_fp_config"] > 0 and dev["max_mem_alloc_size"] >= CHUNK, "FP16 or allocation")
    slabs = record["pool"]["slabs"]
    require(len(slabs) == BLOCKS, "pool incomplete")
    for i, slab in enumerate(slabs):
        require(slab == {"tag": SEEDS[session] + 65537 * i, "bytes_checked": CHUNK}, "slab")
    require(CHUNK * len(slabs) <= dev["global_mem_size"], "pool above reported memory")
    require(
        host["available_kib"] >= 5 * 1024**2 and record["pool"]["after_fill_available_kib"] > 0,
        "memory log",
    )
    require(list(record["cases"]) == order(session), "missing, added or reordered case")
    for name, dims in cases().items():
        result = record["cases"][name]
        require(tuple(result["shape"]) == dims, f"shape {name}")
        for key, count in (("warmup_ns", WARM), ("kernel_ns", REPEATS)):
            times = result[key]
            require(len(times) == count and all(type(t) is int and t > 0 for t in times), name)
        if len(dims) == 5:
            require(0 <= result["max_abs_error"] <= 1e-4, f"FP16 attention check {name}")
            size = dims[0] * dims[1] * dims[-1]
        else:
            require(result["mismatches"] == 0, f"numerical check {name}")
            size = dims[0] // 128 if len(dims) == 1 else dims[0] * dims[2]
        require(result["checked"] == size and math.isfinite(result["first"]), name)
    return record


def work(shape):
    if len(shape) == 1:
        return shape[0]
    if len(shape) == 3:
        return 2 * math.prod(shape)
    batch, h, _, tokens, dim = shape
    return 4 * batch * h * tokens * dim


def family(name):
    if name.endswith(("attention", "stream")):
        return [name]
    return [f"{name}_{op}" for op in PROJECTIONS]


def fit(times):
    # All quantities here come from the fit set only.
    dense = [n for n, shape in cases().items() if len(shape) == 3 and not n.startswith("check_")]
    rates = {name: work(cases()[name]) * 1e9 / times[name] for name in dense}
    peak_case = max(rates, key=rates.get)
    peak = rates[peak_case]
    rates_by_kind = {}
    for kind in ("stream", *TRAIN):
        group = family(kind)
        rates_by_kind[kind] = (
            sum(work(cases()[n]) for n in group) * 1e9 / sum(times[n] for n in group)
        )
    efficiency = {k: rates_by_kind[k] / peak for k in TRAIN}
    require(all(0 < e <= 1 for e in efficiency.values()), "efficiency out of range")
    return peak_case, peak, rates_by_kind, efficiency


def held_out(times, rates):
    for kind, rate in rates.items():
        group = family("check_" + kind)
        observed = sum(times[n] for n in group)
        prediction = sum(work(cases()[n]) for n in group) * 1e9 / rate
        yield kind, observed, prediction, (prediction / observed - 1) * 100


def replay():
    runs = [read_raw(s) for s in range(len(SEEDS))]
    for run in runs:
        d = run["device"]
        print(
            f"{run['session']}: {d['device_id']} {d['max_clock_frequency']} MHz, "
            f"{d['global_mem_size']:,} global, {d['max_mem_alloc_size']:,} max allocation"
        )
    require(all(r["device"] == runs[0]["device"] for r in runs), "device changed")
    nbytes = min(sum(s["bytes_checked"] for s in r["pool"]["slabs"]) for r in runs)
    print(f"Verified logical pool: {nbytes:,} bytes in all {len(runs)} sessions")
    times = {}
    for name in cases():
        samples = [median(run["cases"][name]["kernel_ns"]) for run in runs]
        times[name] = median(samples)
        print(f"{name:24} ns {samples} -> {times[name]}")
    peak_case, peak, rates, efficiency = fit(times)
    print(
        f"Read {rates['stream'] / 1e9:.4f} GB/s, {100 * rates['stream'] / DDR_LIMIT:.2f}% "
        f"of the conditional {DDR_LIMIT / 1e9:g} GB/s interface ceiling"
    )
    print(f"Peak {peak_case} {peak / 1e9:.4f} GFLOP/s")
    for k in TRAIN:
        print(f"{k:12} {rates[k] / 1e9:.4f} GFLOP/s, efficiency {efficiency[k]:.8f}")
    for kind, obs, predicted, diff in held_out(times, rates):
        print(
            f"Check {kind:10} observed {obs / 1e6:.6f} ms, "
            f"estimated {predicted / 1e6:.6f} ms, {diff:+.2f}%"
        )
    return {
        "bytes": nbytes,
        "read": round(rates["stream"]),
        "peak": round(peak),
        "efficiency": {k: round(v, 8) for k, v in efficiency.items()},
    }


def compare(values, machine):
    dev = machine["device"]
    require(
        machine["device_count"] == 1 and not machine["capabilities"]["decode_from_host"], "devices"
    )
    (top,) = machine["topology"]
    require((top["devices"], top["bytes_per_s"], top["hop_ns"]) == (1, 0, 0), "topology")
    (bus,) = dev["paths"]
    (mem,) = dev["tiers"]
    require(bus["read_bytes_per_s"] == values["read"] and mem["path"] == bus["id"], "read")
    require(mem["capacity_bytes"] == values["bytes"] and mem["kind"] == "ddr", "capacity")
    require(
        mem["kv_formats"] == ["fp16"] and set(mem["uses"]) == {"weights", "kv", "scratch"}, "tier"
    )
    require(dev["compute"]["peak_flops_per_s"] == {"fp16": values["peak"]}, "compute")
    require(dev["compute"]["efficiency"] == values["efficiency"], "efficiencies")
    for section in (machine, top, bus, mem, dev["compute"]):
        require(
            section["source"]["confidence"] == "measured" and section["source"]["ref"].strip(),
            "source",
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--values", action="store_true", help="print numbers before checking a machine"
    )
    args = cli.parse_args()
    values = replay()
    print(json.dumps(values, sort_keys=True))
    if not args.values:
        compare(values, yaml.safe_load(MACHINE.read_text("utf-8")))
        print("Machine matches the three captures.")


if __name__ == "__main__":
    main()
