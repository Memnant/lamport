"""Capture resident CUDA workloads on one RTX 5070 Ti Laptop GPU, or replay on CPU."""

from __future__ import annotations

import argparse
import ctypes as ct
import datetime as dt
import hashlib
import json
import random
import re
import statistics
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

GPU = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
MACHINE = "rtx5070ti-laptop-1"
EVIDENCE = "experiments/rtx5070ti_laptop/probe.json"
VENDOR = "https://www.nvidia.com/en-us/geforce/laptops/compare/"
MIB = 1 << 20
THREADS, READ_BLOCKS = 128, 512
WARM, TRIALS = 4, 11
LOOPS, CHAINS, BLOCKS_PER_SM = 2048, 8, 8
FIT_MIB, REFERENCE_MIB = (256, 384, 512), 768
SEED = 5070
GUARD = b"\xa5" * 64
FORMATS = {"f16": 0x3C003C00, "bf16": 0x3F803F80}
# CUDA Driver API, CUdevice_attribute.
ATTRIBUTES = {
    "warp": 10,
    "sm": 16,
    "memory_clock_khz": 36,
    "bus_bits": 37,
    "l2_bytes": 38,
    "cc_major": 75,
    "cc_minor": 76,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def entry(name):
    return f"""
.visible .entry {name}(
    .param .u64 target, .param .u64 source, .param .u32 trips, .param .u32 operand
) {{
    .reg .u64 %dst, %pos;
    .reg .u32 %lane, %bid, %dim, %n;
    .reg .pred %again;
    ld.param.u64 %dst, [target];
    ld.param.u32 %n, [trips];
    mov.u32 %lane, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %dim, %ntid.x;
    mad.lo.u32 %lane, %bid, %dim, %lane;
    mul.wide.u32 %pos, %lane, 16;
"""


def vector(prefix, first=0):
    return "{" + ",".join(f"%{prefix}{i}" for i in range(first, first + 4)) + "}"


def read_kernel():
    # One grid pass consumes exactly 1 MiB. Four independent 128-bit loads per lane.
    asm = [
        entry("stream"),
        """
    .reg .u64 %src, %counter;
    .reg .u32 %x<4>, %v<16>, %bytes;
    ld.param.u64 %src, [source];
    add.u64 %src, %src, %pos;
    shr.u64 %counter, %pos, 2;
    add.u64 %counter, %dst, %counter;
    add.u64 %counter, %counter, 1048576;
    add.u64 %dst, %dst, %pos;
    mov.u32 %bytes, 0;
    mov.u32 %x0, 0; mov.u32 %x1, 0; mov.u32 %x2, 0; mov.u32 %x3, 0;
read_more:
""",
    ]
    for i in range(4):
        asm.append(f"ld.global.cg.v4.u32 {vector('v', 4 * i)}, [%src+{MIB * i}];")
    for j in range(16):
        asm.append(f"xor.b32 %x{j % 4}, %x{j % 4}, %v{j};")
    asm.extend(
        [
            f"add.u64 %src, %src, {4 * MIB};",
            "add.u32 %bytes, %bytes, 64;",
            "sub.u32 %n, %n, 1; setp.ne.u32 %again, %n, 0; @%again bra read_more;",
            f"st.global.v4.u32 [%dst], {vector('x')};",
            "st.global.u32 [%counter], %bytes; ret; }",
        ]
    )
    return "\n".join(asm)


def dense_kernel(fmt, lanes):
    # Different left operands prevent eight identical chains. The right operand
    # is a pair of ones passed at launch. Store every accumulator for checking.
    asm = [
        entry(f"dense_{fmt}"),
        f".reg .b32 %a<{CHAINS}>, %b; .reg .f32 %c<{4 * CHAINS}>;",
        "ld.param.b32 %b, [operand]; add.u64 %dst, %dst, %pos;",
    ]
    for i in range(CHAINS):
        code = "e" if fmt == "f16" else "f"
        half = struct.pack("<" + code, i + 1)[-2:]
        asm.append(f"mov.b32 %a{i}, 0x{int.from_bytes(half * 2, 'little'):08x};")
    asm.extend(f"mov.f32 %c{i}, 0f00000000;" for i in range(4 * CHAINS))
    asm.append("accumulate:")
    for i in range(CHAINS):
        c = vector("c", 4 * i)
        a = "{" + ",".join([f"%a{i}"] * 4) + "}"
        instr = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
        asm.append(f"{instr} {c}, {a}, {{%b,%b}}, {c};")
    asm.append("sub.u32 %n, %n, 1; setp.ne.u32 %again, %n, 0; @%again bra accumulate;")
    for i in range(CHAINS):
        asm.append(f"st.global.v4.f32 [%dst+{16 * i * lanes}], {vector('c', 4 * i)};")
    return "\n".join([*asm, "ret; }"])


def ptx(lanes):
    code = [
        ".version 7.0\n.target sm_80\n.address_size 64",
        read_kernel(),
        *(dense_kernel(fmt, lanes) for fmt in FORMATS),
    ]
    return ("\n".join(code) + "\n").encode("ascii")


def dense_expected(lanes):
    # Dot products of length 16. All products and sums are exact in FP32 here.
    return b"".join(struct.pack("<f", 16 * LOOPS * k) * (4 * lanes) for k in range(1, CHAINS + 1))


def stream_expected(upload, sizes, chunk=MIB):
    """Upload one deterministic slab at a time, keeping only prefix XOR references."""
    rng, digest = random.Random(SEED), hashlib.sha256()
    refs, checksum = {}, 0
    for i in range(max(sizes)):
        data = rng.randbytes(chunk)
        upload(i * chunk, data)
        digest.update(data)
        checksum ^= int.from_bytes(data, "little")
        if i + 1 in sizes:
            counts = struct.pack("<I", (i + 1) * 16) * (chunk // 16)
            refs[i + 1] = checksum.to_bytes(chunk, "little") + counts
    return refs, digest.hexdigest()


# Explicit 64-bit host pointers, device addresses, byte counts and CUDA handles.
PTR, ADDR, SIZE = ct.c_void_p, ct.c_uint64, ct.c_size_t
INT, UINT = ct.c_int, ct.c_uint
SIGNATURES = {
    "cuInit": (UINT,),
    "cuDriverGetVersion": (PTR,),
    "cuDeviceGet": (PTR, INT),
    "cuDeviceGetName": (PTR, INT, INT),
    "cuDeviceGetAttribute": (PTR, INT, INT),
    "cuDeviceTotalMem_v2": (PTR, INT),
    "cuDevicePrimaryCtxRetain": (PTR, INT),
    "cuDevicePrimaryCtxRelease_v2": (INT,),
    "cuCtxPushCurrent_v2": (PTR,),
    "cuCtxPopCurrent_v2": (PTR,),
    "cuMemGetInfo_v2": (PTR, PTR),
    "cuMemAlloc_v2": (PTR, SIZE),
    "cuMemFree_v2": (ADDR,),
    "cuMemsetD8_v2": (ADDR, ct.c_ubyte, SIZE),
    "cuMemcpyHtoD_v2": (ADDR, PTR, SIZE),
    "cuMemcpyDtoH_v2": (PTR, ADDR, SIZE),
    "cuModuleLoadDataEx": (PTR, ct.c_char_p, UINT, PTR, PTR),
    "cuModuleGetFunction": (PTR, PTR, ct.c_char_p),
    "cuModuleUnload": (PTR,),
    "cuLaunchKernel": (PTR, UINT, UINT, UINT, UINT, UINT, UINT, UINT, PTR, PTR, PTR),
    "cuEventCreate": (PTR, UINT),
    "cuEventRecord": (PTR, PTR),
    "cuEventSynchronize": (PTR,),
    "cuEventElapsedTime": (PTR, PTR, PTR),
    "cuEventDestroy_v2": (PTR,),
}


def driver():
    dll = ct.WinDLL("nvcuda.dll", winmode=0x800)  # System32 only.
    for name, signature in SIGNATURES.items():
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = signature, INT

    def call(name, *args):
        rc = getattr(dll, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed with CUDA status {rc}")

    return call


def driver_release():
    # Optional system-wide version string. No device IDs or process queries.
    try:
        lib = ct.WinDLL("nvml.dll", winmode=0x800)
        if lib.nvmlInit_v2() == 0:
            try:
                buf = ct.create_string_buffer(96)
                if lib.nvmlSystemGetDriverVersion(buf, len(buf)) == 0 and re.fullmatch(
                    rb"[0-9]{3}\.[0-9]{1,3}", buf.value
                ):
                    return buf.value.decode("ascii")
            finally:
                lib.nvmlShutdown()
    except (AttributeError, OSError):
        pass
    return None


def require_ac():
    # SYSTEM_POWER_STATUS is 4 BYTE + 2 DWORD. First byte is ACLineStatus.
    info = (ct.c_ubyte * 12)()
    ok = ct.WinDLL("kernel32.dll", winmode=0x800).GetSystemPowerStatus(info)
    require(ok and info[0] == 1, "AC power is required and must be detectable")


def check_device(info):
    require(info["name"] == GPU, "unexpected GPU on CUDA ordinal 0")
    require(info["bus_bits"] == 192 and info["warp"] == 32, "unexpected bus or warp width")
    require(0 < info["sm"] <= 64, "unexpected SM count")
    require(info["cc_major"] == 12 and info["cc_minor"] == 0, "expected SM120")
    require(0 < 4 * info["l2_bytes"] <= min(FIT_MIB) * MIB, "L2 size outside protocol")
    require(12_000_000_000 <= info["visible_bytes"] <= 12288 * MIB, "expected 12 GB")
    require(info["cuda_driver_api"] >= 12080, "CUDA driver API 12.8 or later required")


def begin(call, stack):
    dev, api, name, capacity = INT(), INT(), ct.create_string_buffer(128), SIZE()
    call("cuInit", 0)
    call("cuDriverGetVersion", ct.byref(api))
    call("cuDeviceGet", ct.byref(dev), 0)
    call("cuDeviceGetName", name, len(name), dev)
    require(name.value == GPU.encode("ascii"), "wrong device on CUDA ordinal 0")
    call("cuDeviceTotalMem_v2", ct.byref(capacity), dev)
    info = {"name": GPU, "visible_bytes": capacity.value, "cuda_driver_api": api.value}
    for key, attr in ATTRIBUTES.items():
        value = INT()
        call("cuDeviceGetAttribute", ct.byref(value), attr, dev)
        info[key] = value.value
    check_device(info)
    context = PTR()
    call("cuDevicePrimaryCtxRetain", ct.byref(context), dev)
    stack.callback(call, "cuDevicePrimaryCtxRelease_v2", dev)
    call("cuCtxPushCurrent_v2", context)
    stack.callback(call, "cuCtxPopCurrent_v2", ct.byref(context))
    return info


def memory(call):
    free, total = SIZE(), SIZE()
    call("cuMemGetInfo_v2", ct.byref(free), ct.byref(total))
    require(0 < free.value <= total.value, "invalid CUDA memory snapshot")
    return {"free_bytes": free.value, "total_bytes": total.value}


def compile_module(call, stack, lanes):
    module, log = PTR(), ct.create_string_buffer(4096)
    opts = (INT * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER and its byte size.
    values = (PTR * 2)(ct.addressof(log), len(log))
    try:
        call("cuModuleLoadDataEx", ct.byref(module), ptx(lanes), 2, opts, values)
    except RuntimeError as exc:
        # Report PTX line numbers only, never vendor diagnostic paths.
        lines = re.findall(rb"line\s+([0-9]{1,5})", log.value, re.I)
        raise RuntimeError(f"{exc}, PTX lines {[int(n) for n in lines[:8]]}") from None
    stack.callback(call, "cuModuleUnload", module)
    return module


def allocate(call, stack, size):
    ptr = ADDR()
    call("cuMemAlloc_v2", ct.byref(ptr), size)
    stack.callback(call, "cuMemFree_v2", ptr)
    return ptr.value


def timed(call, module, name, blocks, params, expected, stack):
    fn, start, stop = PTR(), PTR(), PTR()
    call("cuModuleGetFunction", ct.byref(fn), module, name.encode("ascii"))
    for event in (start, stop):
        call("cuEventCreate", ct.byref(event), 0)
        stack.callback(call, "cuEventDestroy_v2", event)
    wanted = GUARD + expected + GUARD
    base = allocate(call, stack, len(wanted))
    actual = ct.create_string_buffer(len(wanted))
    args = (ADDR(base + len(GUARD)), *params)
    argv = (PTR * len(args))(*(ct.addressof(x) for x in args))
    samples, ms = [], ct.c_float()
    for _ in range(WARM + TRIALS):
        require_ac()
        call("cuMemsetD8_v2", base, GUARD[0], len(wanted))
        call("cuEventRecord", start, None)
        call("cuLaunchKernel", fn, blocks, 1, 1, THREADS, 1, 1, 0, None, argv, None)
        call("cuEventRecord", stop, None)
        call("cuEventSynchronize", stop)
        call("cuEventElapsedTime", ct.byref(ms), start, stop)
        require(0 < ms.value < 250, f"{name} outside timing limits, stop capture")
        call("cuMemcpyDtoH_v2", actual, base, len(wanted))
        require(actual.raw == wanted, f"{name} output or guard mismatch")
        samples.append(ms.value)
    return samples[:WARM], samples[WARM:]


def dense_flops(sm):
    warps = sm * BLOCKS_PER_SM * THREADS // 32
    return warps * LOOPS * CHAINS * 2 * 16 * 8 * 16


def capture(call):
    require_ac()
    with ExitStack() as session:
        info = begin(call, session)
        info["nvidia_driver"] = driver_release()
        blocks = info["sm"] * BLOCKS_PER_SM
        lanes = blocks * THREADS
        before = memory(call)
        require(before["free_bytes"] >= 2048 * MIB, "need at least 2 GiB CUDA free")
        module = compile_module(call, session, lanes)
        warm, dense, reads = {}, {}, {}
        with ExitStack() as buffers:
            require_ac()
            require(memory(call)["free_bytes"] >= 2048 * MIB, "need 2 GiB before allocation")
            base = allocate(call, buffers, REFERENCE_MIB * MIB)

            def upload(offset, data):
                call("cuMemcpyHtoD_v2", base + offset, ct.c_char_p(data), len(data))

            sizes = (REFERENCE_MIB, *FIT_MIB)
            refs, digest = stream_expected(upload, sizes)
            for fmt, unit in FORMATS.items():
                args = (ADDR(0), UINT(LOOPS), UINT(unit))
                with ExitStack() as trial:
                    warm[fmt], dense[fmt] = timed(
                        call, module, f"dense_{fmt}", blocks, args, dense_expected(lanes), trial
                    )
            for size in sizes:
                require(size % 4 == 0 and THREADS * READ_BLOCKS * 16 == MIB, "stride")
                args = (ADDR(base), UINT(size // 4), UINT(0))
                key = str(size)
                with ExitStack() as trial:
                    warm[key], reads[key] = timed(
                        call, module, "stream", READ_BLOCKS, args, refs[size], trial
                    )
        after = memory(call)
        require_ac()
    return {
        "machine": MACHINE,
        "date_utc": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "python": ".".join(map(str, sys.version_info[:3])),
        "device": info,
        "memory_before": before,
        "memory_after": after,
        "ac_checks_passed": True,
        "dense_flops": dense_flops(info["sm"]),
        "dense_ms": dense,
        "input_sha256": digest,
        "reference_mib_ms": {str(REFERENCE_MIB): reads.pop(str(REFERENCE_MIB))},
        "read_mib_ms": reads,
        "warmup_ms": warm,
        "checked_launches": len(warm) * (WARM + TRIALS),
    }


def validate(data):
    info = data["device"]
    check_device(info)
    require(data["machine"] == MACHINE and data["ac_checks_passed"] is True, "wrong run")
    release = info["nvidia_driver"]
    require(release is None or re.fullmatch(r"[0-9]{3}\.[0-9]{1,3}", release), "driver")
    require(type(info["cuda_driver_api"]) is int, "invalid CUDA version")
    require(data["memory_before"]["free_bytes"] >= 2048 * MIB, "low starting VRAM")
    for section in ("memory_before", "memory_after"):
        snapshot = data[section]
        require(0 < snapshot["free_bytes"] <= snapshot["total_bytes"], "memory snapshot")
    require(data["dense_flops"] == dense_flops(info["sm"]), "wrong operation count")
    require(re.fullmatch("[0-9a-f]{64}", data["input_sha256"]), "invalid data digest")
    fit = {str(i) for i in FIT_MIB}
    reference = {str(REFERENCE_MIB)}
    sections = {
        "reference_mib_ms": reference,
        "read_mib_ms": fit,
        "dense_ms": set(FORMATS),
        "warmup_ms": {*FORMATS, *fit, *reference},
    }
    for key, keys in sections.items():
        require(set(data[key]) == keys, f"unexpected keys in {key}")
        count = WARM if key == "warmup_ms" else TRIALS
        for values in data[key].values():
            require(len(values) == count, f"wrong sample count in {key}")
            require(all(type(t) in (float, int) and 0 < t < 250 for t in values), key)
    require(data["checked_launches"] == len(sections["warmup_ms"]) * (WARM + TRIALS), "count")


def derive(data):
    validate(data)
    info = data["device"]
    driver_id = info["nvidia_driver"] or "not reported"
    api = info["cuda_driver_api"]
    env = f"Windows x64, {GPU}, NVIDIA {driver_id}, CUDA driver API {api}, PTX 7.0"
    kit = [f"machine: {MACHINE}", f'environment: "{env}"', "bandwidth:"]
    rates = []
    for size in FIT_MIB:
        for ms in data["read_mib_ms"][str(size)]:
            count, seconds = size * MIB, ms / 1000
            rates.append(count / seconds)
            kit.append(f"  - {{tier: gddr, bytes: {count}, seconds: {seconds!r}}}")
    bw = round(REFERENCE_MIB * MIB / (min(data["reference_mib_ms"][str(REFERENCE_MIB)]) / 1000))
    peaks = {
        fmt: round(data["dense_flops"] / (min(data["dense_ms"][fmt]) / 1000)) for fmt in FORMATS
    }
    machine = f"""# Single-device resident allocation. Decimal board capacity is nominal.
# Context-specific CUDA free/total snapshots are separate fields in probe.json.
schema: machine-v1
name: {MACHINE}
description: "One {GPU} (12 GB GDDR7), resident inference"
cost_kind: layerwise
device_count: 1
device:
  paths:
    - id: gddr
      read_bytes_per_s: {bw}
      source:
        ref: >-
          {EVIDENCE}, {REFERENCE_MIB} MiB divided by the fastest
          reference_mib_ms time in seconds. Attained payload read rate in B/s,
          separate from the three calibration sizes.
        confidence: measured
  tiers:
    - name: gddr
      kind: gddr
      path: gddr
      capacity_bytes: 12GB
      kv_formats: [fp16, bf16]
      uses: [weights, kv, scratch]
      source:
        ref: "{VENDOR} RTX 5070 Ti Laptop, 12 GB GDDR7, 192-bit."
        confidence: vendor_doc
  compute:
    peak_flops_per_s: {{fp16: {peaks["f16"]}, bf16: {peaks["bf16"]}}}
    efficiency: {{decode: 0.7, prefill: 0.75, attention: 0.6}}
    source:
      ref: >-
        Dense FP32-accumulate MMA rates from {EVIDENCE},
        dense_flops divided by the fastest dense_ms per type in seconds.
        Efficiencies are assumptions inherited from machines/rtx4060-laptop-1.yaml.
      confidence: assumed
topology:
  - level: node
    devices: 1
    bytes_per_s: 0
    hop_ns: 0
    source:
      ref: "{EVIDENCE}, one CUDA device selected and no inter-device path."
      confidence: measured
capabilities:
  hal_level: 0
  decode_from_host: false
source:
  ref: "{VENDOR} NVIDIA laptop comparison, RTX 5070 Ti Laptop GPU."
  confidence: vendor_doc
"""
    mean = statistics.mean(rates)
    return machine, "\n".join(kit) + "\n", bw, mean, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true", help="execute the fixed GPU protocol")
    mode.add_argument("--replay", type=Path, help="rebuild both YAML files without GPU access")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = [f"{MACHINE}.yaml", "bandwidth.yaml"]
    if args.capture:
        names.append("probe.json")
    require(not any((args.out / n).exists() for n in names), "output exists, use a fresh folder")
    if args.capture:
        require(sys.platform == "win32" and ct.sizeof(PTR) == 8, "Windows x64 required")
        require_ac()
        data = capture(driver())
    else:
        data = json.loads(args.replay.read_text(encoding="ascii"))
    machine, kit, bw, mean, peaks = derive(data)
    files = {names[0]: machine, names[1]: kit}
    if args.capture:
        files["probe.json"] = json.dumps(data, indent=2, allow_nan=False) + "\n"
    for name, body in files.items():
        with (args.out / name).open("x", encoding="ascii", newline="\n") as output:
            output.write(body)
    print(f"FP16 {peaks['f16'] / 1e12:.3f}, BF16 {peaks['bf16'] / 1e12:.3f} TFLOP/s")
    print(f"Independent {bw / 1e9:.3f}, fit mean {mean / 1e9:.3f} GB/s")
    if mean > bw:
        print("Note: Lamport caps fitted tier bandwidth at the measured path rate.")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        sys.exit(f"Operating system error {exc.errno}, check system DLLs or file access")
    except (KeyError, AttributeError, TypeError, json.JSONDecodeError):
        sys.exit("Missing driver API or invalid probe record")
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
