"""Windows capture only. The installed CPU replay has no OpenCL dependency."""

import argparse
import ctypes as ct
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyopencl as cl
from protocol import BLOCKS, CHUNK, HERE, REPEATS, SEEDS, WARM, cases, order


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def host():
    # Only these non-identifying technical fields leave the query.
    script = """
    $ErrorActionPreference = 'Stop'
    $memory = Get-CimInstance -ClassName Win32_OperatingSystem
    $dimms = @(Get-CimInstance -ClassName Win32_PhysicalMemory |
        Select-Object Capacity,DataWidth,ConfiguredClockSpeed,SMBIOSMemoryType)
    $cpu = (Get-CimInstance -ClassName Win32_Processor).Name
    [pscustomobject]@{cpu=$cpu; memory=$dimms; available_kib=$memory.FreePhysicalMemory;
        visible_kib=$memory.TotalVisibleMemorySize} | ConvertTo-Json -Compress -Depth 4
    """
    return json.loads(
        subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    )


def intel_id(device):
    # cl_intel_device_attribute_query, CL_DEVICE_ID_INTEL (cl_uint).
    value = ct.c_uint32()
    query = ct.WinDLL("OpenCL.dll", winmode=0x800).clGetDeviceInfo
    query.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    query.restype = ct.c_int32
    rc = query(device.int_ptr, 0x4251, ct.sizeof(value), ct.byref(value), None)
    check(rc == 0, f"Product ID query failed: {rc}")
    return value.value


def select():
    devs = [
        d
        for p in cl.get_platforms()
        for d in p.get_devices(cl.device_type.GPU)
        if d.vendor_id == 0x8086
        and "cl_intel_device_attribute_query" in d.extensions.split()
        and intel_id(d) == 0x7D67
    ]
    check(len(devs) == 1, "Expected exactly one 0x7D67")
    d = devs[0]
    check("cl_khr_fp16" in d.extensions.split() and d.host_unified_memory, "FP16 and UMA required")
    return d


def facts(d):
    names = (
        "name",
        "vendor_id",
        "driver_version",
        "version",
        "max_compute_units",
        "max_clock_frequency",
        "global_mem_size",
        "max_mem_alloc_size",
        "host_unified_memory",
        "global_mem_cache_size",
        "local_mem_size",
        "half_fp_config",
        "native_vector_width_half",
        "profiling_timer_resolution",
    )
    return {**{name: getattr(d, name) for name in names}, "device_id": hex(intel_id(d))}


def salt(seed, block):
    return np.uint32(seed + 65537 * block)


def pattern(start, count, tag):
    i = np.arange(start, start + count, dtype=np.uint32)
    return (i ^ tag) * np.uint32(2654435761) + (i >> 3)


def verify_pool(queue, program, pool, seed):
    stamp = program.stamp
    for i, buf in enumerate(pool):
        stamp(queue, (CHUNK // 4,), (128,), buf, salt(seed, i))
    queue.finish()
    free = host()["available_kib"]
    copied = np.empty(1 << 21, dtype=np.uint32)
    checked = []
    for i, buf in enumerate(pool):
        for start in range(0, CHUNK // 4, copied.size):
            cl.enqueue_copy(queue, copied, buf, src_offset=start * 4, is_blocking=True)
            check(np.array_equal(copied, pattern(start, copied.size, salt(seed, i))), "pool data")
        checked.append({"tag": int(salt(seed, i)), "bytes_checked": CHUNK})
    return {"after_fill_available_kib": free, "slabs": checked}


def measure(kernel, queue, grid, group, args):
    kernel.set_args(*args)
    elapsed = []
    for _ in range(WARM + REPEATS):
        event = cl.enqueue_nd_range_kernel(queue, kernel, grid, group)
        event.wait()
        elapsed.append(event.profile.end - event.profile.start)
    check(min(elapsed) > 0, "nonpositive time")
    return {"warmup_ns": elapsed[:WARM], "kernel_ns": elapsed[WARM:]}


def run_stream(q, kernel, pool, size, tag):
    # Buffer 0 still contains the stamp. Projection and attention work uses buffers 2..5.
    groups = size // (32 * 16)
    timing = measure(kernel, q, (groups,), (128,), (pool[0], pool[1]))
    got = np.empty(groups * 4, dtype=np.uint32)
    cl.enqueue_copy(q, got, pool[1], is_blocking=True)
    expected = np.zeros_like(got)
    for offset in range(0, size // 4, got.size):
        expected += pattern(offset, got.size, tag)
    check(np.array_equal(expected, got), "stream reduction")
    return dict(timing, checked=got.size, mismatches=0, first=int(got[0]))


def signs(rng, shape):
    # Bounded non-zero dyadic inputs make the selected FP16 sums exact.
    return (rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1).astype(np.float16) * np.float16(
        0.125
    )


def run_projection(q, kernels, pool, shape, rng):
    m, k, n = shape
    a, w = signs(rng, (m, k)), signs(rng, (k, n))
    cl.enqueue_copy(q, pool[2], a)
    cl.enqueue_copy(q, pool[3], w)
    if m <= 8:
        kernel, grid, group = kernels["decode"], (n // 8, m * 8), (16, 8)
    else:
        kernel, grid, group = kernels["wide"], (n // 8, m // 4), (16, 4)
    args = (*pool[2:5], np.uint32(k), np.uint32(n // 8))
    timing = measure(kernel, q, grid, group, args)
    got = np.empty((m, n), dtype=np.float16)
    cl.enqueue_copy(q, got, pool[4], is_blocking=True)
    ref = a.astype(np.float32) @ w.astype(np.float32)
    check(np.array_equal(got, ref), "dense output")
    return dict(timing, checked=got.size, mismatches=0, first=float(got[0, 0]))


def run_attention(q, kernel, pool, shape, rng):
    batch, heads, kv, tokens, dim = shape
    query = signs(rng, (batch, heads, dim))
    # Keep logits and probabilities non-constant and far from overflow.
    key, val = (signs(rng, (batch, kv, tokens, dim)) * np.float16(4) for _ in range(2))
    for dest, src in zip(pool[2:5], (query, key, val), strict=True):
        cl.enqueue_copy(q, dest, src)
    args = (*pool[2:6], np.uint32(tokens))
    timing = measure(kernel, q, (batch * heads * dim,), (dim,), args)
    got = np.empty_like(query)
    cl.enqueue_copy(q, got, pool[5], is_blocking=True)
    q64 = query.astype(np.float64).reshape(batch, kv, heads // kv, dim)
    logits = np.einsum("bkhd,bktd->bkht", q64, key.astype(np.float64)) / dim**0.5
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    ref = np.einsum("bkht,bktd->bkhd", weights, val.astype(np.float64)).reshape(query.shape)
    err = float(np.max(np.abs(got - ref)))
    check(err <= 0.0001, f"attention max absolute error {err}")
    return dict(timing, checked=got.size, max_abs_error=err, first=float(got[0, 0, 0]))


def capture(session):
    seed = SEEDS[session]
    info = host()
    check("275HX" in info["cpu"], "This profile requires the 275HX")
    check(
        info["available_kib"] >= 5 * (1 << 20), "Need 5 GiB of available system memory for capture"
    )
    d = select()
    context = cl.Context([d])
    check(context.devices == [d], "single GPU required")
    queue = cl.CommandQueue(context, properties=cl.command_queue_properties.PROFILING_ENABLE)
    source = (HERE / "kernels.cl").read_bytes()
    program = cl.Program(context, source.decode()).build(options=["-cl-std=CL1.2"], cache_dir=False)
    kernels = {k.function_name: k for k in program.all_kernels()}
    pool = [cl.Buffer(context, cl.mem_flags.READ_WRITE, size=CHUNK) for _ in range(BLOCKS)]
    budget = verify_pool(queue, program, pool, seed)
    measures = {}
    for name in order(session):
        shape = cases()[name]
        # Each shape gets the same seed mapping independently of execution order.
        rng = np.random.default_rng([seed, list(cases()).index(name)])
        if len(shape) == 1:
            record = run_stream(queue, kernels["stream"], pool, shape[0], salt(seed, 0))
        elif len(shape) == 3:
            record = run_projection(queue, kernels, pool, shape, rng)
        else:
            record = run_attention(queue, kernels["attend"], pool, shape, rng)
        measures[name] = dict(record, shape=shape)
    return {
        "session": session,
        "seed": seed,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            name: hashlib.sha256((HERE / name).read_text("utf-8").encode()).hexdigest()
            for name in ("protocol.py", "kernels.cl", "capture.py")
        },
        "versions": {
            "python": platform.python_version(),
            "pyopencl": cl.VERSION_TEXT,
            "numpy": np.__version__,
        },
        "host": info,
        "device": facts(d),
        "context_devices": len(context.devices),
        "pool": budget,
        "cases": measures,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("session", type=int, choices=range(len(SEEDS)))
    cli.add_argument("output", type=Path, help="A new JSON file")
    args = cli.parse_args()
    check(not args.output.exists(), "Choose an unused output file")
    record = capture(args.session)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Session {args.session}: pool verified, {len(record['cases'])} numerical checks passed")


if __name__ == "__main__":
    main()
