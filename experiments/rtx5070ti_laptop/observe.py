"""Collect one block on AC with read-only NVML monitoring. Never change GPU settings."""

import argparse
import csv
import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect
import probe

MODEL = "09a3dc00951e7ff3f1336acc943fd53fa545c37bf29c289503835b62fcce4580"
FIELDS = ("utc", "temperature_c", "free_mib", "gpu_percent", "sm_mhz", "memory_mhz", "power_mw")


class Device:
    def __init__(self):
        self.lib = ct.WinDLL("nvml.dll", winmode=0x800)
        self.handle = ct.c_void_p()

    def call(self, name, *args):
        rc = getattr(self.lib, "nvmlDeviceGet" + name)(self.handle, *args)
        if rc:
            raise RuntimeError(f"NVML {name} status {rc}")

    def __enter__(self):
        probe.require_ac()
        collect.check(self.lib.nvmlInit_v2() == 0, "NVML init")
        try:
            rc = self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle))
            collect.check(rc == 0 and self.handle.value, "no GPU handle")
            buf = ct.create_string_buffer(128)
            self.call("Name", buf, len(buf))
            collect.check(buf.value == collect.GPU.encode(), "wrong GPU")
            return self
        except BaseException:
            self.lib.nvmlShutdown()
            raise

    def __exit__(self, *_):
        self.lib.nvmlShutdown()

    def read(self, name, *args):
        value = ct.c_uint()
        self.call(name, *args, ct.byref(value))
        return value.value

    def sample(self):
        probe.require_ac()
        # nvmlMemory_t fields total, free, used. Utilization contains GPU and memory.
        mem = (ct.c_uint64 * 3)()
        util = (ct.c_uint * 2)()
        self.call("MemoryInfo", mem)
        self.call("UtilizationRates", util)
        return (
            collect.utc(),
            self.read("Temperature", 0),
            mem[1] >> 20,
            util[0],
            self.read("ClockInfo", 1),
            self.read("ClockInfo", 2),
            self.read("PowerUsage"),
        )


def start_allowed(row):
    return 0 < row[1] <= 60 and row[2] >= 7168 and 0 <= row[3] <= 15


def monitor(dev, target):
    def run(argv, *, timeout, capture_output, check, **kwargs):
        collect.check(not check and capture_output, "unexpected launcher mode")
        with (target / "sensors.csv").open("x", encoding="ascii", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(FIELDS)

            def sample():
                values = dev.sample()
                writer.writerow(values)
                f.flush()
                collect.check(0 < values[1] < 78, "thermal stop")
                return values

            collect.check(start_allowed(sample()), "conditions changed before start")
            deadline = time.monotonic() + timeout
            with subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs
            ) as child:
                try:
                    while True:
                        remaining = deadline - time.monotonic()
                        collect.check(remaining > 0, "process timed out")
                        try:
                            out, err = child.communicate(timeout=min(0.5, remaining))
                        except subprocess.TimeoutExpired:
                            sample()
                        else:
                            sample()
                            break
                except BaseException:
                    if child.poll() is None:
                        child.kill()
                    child.communicate()
                    raise
            return subprocess.CompletedProcess(argv, child.returncode, out, err)

    return run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="private folder with the bundle, vk/ and GGUF")
    cli.add_argument("out", type=Path)
    cli.add_argument("split", choices=("pilot", "fit", "heldout"))
    cli.add_argument("block", type=int)
    args = cli.parse_args()
    if args.split == "pilot":
        collect.GRID["pilot"] = ((3,), (256,))
        collect.N_BLOCKS["pilot"] = 1
    collect.design(args.split, args.block)
    block = args.out / f"{args.split}-{args.block:02d}"
    d = args.directory
    with Device() as dev:
        if not start_allowed(dev.sample()):
            sys.exit("No launch. Check AC, utilization, temperature and free memory.")
        collect.capture(
            d / "vk" / collect.EXE,
            d / "llama-b13708-bin-win-vulkan-x64.zip",
            d / "qwen3-06b-f16.gguf",
            MODEL,
            args.out,
            args.split,
            args.block,
            launcher=monitor(dev, block),
        )
        rows = collect.read_block(args.out, args.split, args.block, MODEL)
        print(block.name, len(rows), "rows verified")


if __name__ == "__main__":
    main()
