"""CPU-only checks. Simulated samples stay in memory and are never published."""

import ctypes as ct
import io
import json
import math
import re
import struct
import unittest
from contextlib import ExitStack
from functools import reduce
from operator import xor
from pathlib import Path
from unittest.mock import patch

import probe


def device():
    return {
        "name": probe.GPU,
        "warp": 32,
        "sm": 46,
        "cc_major": 12,
        "cc_minor": 0,
        "memory_clock_khz": 1,
        "bus_bits": 192,
        "l2_bytes": 48 << 20,
        "visible_bytes": 12 << 30,
        "cuda_driver_api": 12080,
        "nvidia_driver": None,
    }


class MockDriver:
    """Emulate the driver contract with host buffers and synthetic event times."""

    def __init__(self):
        self.events = []
        self.memory = {}
        self.info = device()
        self.available = 3 << 30
        self.fail = None
        self.elapsed = 1.25
        self.output = b""
        self.launches = []

    def __call__(self, api, *args):
        for expected_type, arg in zip(probe.SIGNATURES[api], args, strict=True):
            expected_type.from_param(arg)
        self.events.append(api)
        if self.fail == api:
            raise RuntimeError("staged failure")
        if api == "cuDeviceGetName":
            args[0].value = self.info["name"].encode()
        elif api == "cuDriverGetVersion":
            args[0]._obj.value = self.info["cuda_driver_api"]
        elif api == "cuDeviceGetAttribute":
            keys = {v: k for k, v in probe.ATTRIBUTES.items()}
            args[0]._obj.value = self.info[keys[args[1]]]
        elif api == "cuDeviceTotalMem_v2":
            args[0]._obj.value = self.info["visible_bytes"]
        elif api == "cuMemGetInfo_v2":
            args[0]._obj.value, args[1]._obj.value = self.available, 12 << 30
        elif api == "cuMemAlloc_v2":
            # Fake a 64-bit device address. Never allocate the large input.
            base = (1 << 34) + (len(self.memory) << 30)
            args[0]._obj.value = base
            self.memory[base] = ct.create_string_buffer(min(args[1], 4096))
        elif api == "cuMemFree_v2":
            del self.memory[args[0].value]
        elif api == "cuMemsetD8_v2":
            base, value, n = args
            if n > len(self.memory[base]):
                raise AssertionError("mock buffer overflow")
            ct.memset(self.memory[base], value, n)
        elif api == "cuLaunchKernel":
            self.launch(*args)
        elif api == "cuEventElapsedTime":
            args[0]._obj.value = self.elapsed
        elif api == "cuMemcpyDtoH_v2":
            out, base, n = args
            if n > min(len(out), len(self.memory[base])):
                raise AssertionError("mock copy overflow")
            ct.memmove(out, self.memory[base], n)

    def launch(self, *args):
        if len(args) != len(probe.SIGNATURES["cuLaunchKernel"]):
            raise AssertionError("bad launch signature")
        argv = args[9]
        ptr = probe.ADDR.from_address(argv[0]).value
        source = probe.ADDR.from_address(argv[1]).value
        trips = probe.UINT.from_address(argv[2]).value
        value = probe.UINT.from_address(argv[3]).value
        self.launches.append((args[1], args[4], source, trips, value))
        storage = self.memory[ptr - len(probe.GUARD)]
        if len(self.output) + len(probe.GUARD) > len(storage):
            raise AssertionError("mock output overflow")
        ct.memmove(ct.byref(storage, len(probe.GUARD)), self.output, len(self.output))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        block = patch.object(ct, "WinDLL", side_effect=AssertionError("offline mock"), create=True)
        block.start()
        self.addCleanup(block.stop)
        self.gpu = MockDriver()

    def simulate(self):
        # Stand-ins keep the test small. Verify the real CPU oracles separately.
        def fake_input(upload, sizes):
            upload(0, b"sample")
            return dict.fromkeys(sizes, b"ok"), "a" * 64

        self.gpu.output = b"ok"
        with (
            patch.object(probe, "stream_expected", fake_input),
            patch.object(probe, "dense_expected", return_value=b"ok"),
            patch.object(probe, "driver_release", return_value=None),
            patch.object(probe, "require_ac"),
        ):
            return probe.capture(self.gpu)

    def test_protocol_and_units(self):
        record = self.simulate()
        self.assertFalse(self.gpu.memory)
        self.assertEqual(len(self.gpu.launches), 90)
        self.assertEqual(self.gpu.launches[0], (368, 128, 0, 2048, 0x3C003C00))
        self.assertEqual(self.gpu.launches[15], (368, 128, 0, 2048, 0x3F803F80))
        for i, size in enumerate((768, 256, 384, 512), start=2):
            blocks, threads, ptr, count, unit = self.gpu.launches[15 * i]
            self.assertEqual(blocks * threads * count * 64, size << 20)
            self.assertEqual((ptr, unit), (1 << 34, 0))
        self.assertEqual(record["dense_flops"], (368 * 4) * 2048 * 8 * 4096)
        record["reference_mib_ms"]["768"][3] = 1.0
        record["dense_ms"]["f16"][4] = 0.5
        machine, kit, bw, mean, peaks = probe.derive(record)
        self.assertEqual(bw, 768 * 2**20 * 1000)
        self.assertEqual(mean, 384 * 2**20 * 800)
        self.assertEqual(peaks["f16"], record["dense_flops"] * 2000)
        self.assertEqual(peaks["bf16"], record["dense_flops"] * 800)
        self.assertIn(f"read_bytes_per_s: {bw}", machine)
        self.assertIn("capacity_bytes: 12GB", machine)
        self.assertIn("confidence: assumed", machine)
        self.assertIn("experiments/rtx5070ti_laptop/probe.json", machine)
        self.assertEqual(kit.count("tier: gddr"), 33)
        self.assertEqual(kit.count("seconds: 0.00125"), 33)
        self.assertNotIn(str(768 << 20), kit)
        for size in (256, 384, 512):
            self.assertEqual(kit.count(f"bytes: {size << 20}"), 11)
        self.assertNotRegex(machine + kit, r"[A-Za-z]:\\|/Users/|/home/")

    def test_kernel_structure_and_matrix_oracle(self):
        asm = probe.ptx(32).decode("ascii")
        self.assertEqual(asm.count(".visible .entry"), 3)
        self.assertEqual(asm.count("ld.global.cg.v4.u32"), 4)
        for fmt in ("f16", "bf16"):
            op = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
            self.assertEqual(asm.count(op), 8)
        self.assertEqual(asm.count("st.global.v4.f32"), 16)
        self.assertNotIn("mma.sp.", asm)
        pairs = re.findall(r"mov\.b32 %a\d, 0x([0-9a-f]{8})", asm)
        self.assertEqual(len(pairs), 16)
        for index, word in enumerate(pairs):
            bits = bytes.fromhex(word)
            self.assertEqual(bits[:2], bits[2:])
            fmt, value = (">e", bits[:2]) if index < 8 else (">f", bits[:2] + b"\0\0")
            self.assertEqual(struct.unpack(fmt, value)[0], 1 + index % 8)
        actual = struct.unpack("<64f", probe.dense_expected(2))
        self.assertEqual(list(actual), [(1 + i // 8) * 32768 for i in range(64)])

    def test_stream_oracle_per_byte_and_per_lane(self):
        slabs = {}
        refs, digest = probe.stream_expected(slabs.__setitem__, (12, 4, 8), 48)
        self.assertEqual(list(slabs), list(range(0, 12 * 48, 48)))
        self.assertEqual(len(digest), 64)
        for size, out in refs.items():
            groups = list(slabs.values())[:size]
            self.assertEqual(out[:48], bytes(reduce(xor, col) for col in zip(*groups, strict=True)))
            self.assertEqual(struct.unpack("<3I", out[48:]), (size * 16,) * 3)

    def test_ineligible_devices_never_launch(self):
        for k, val in (
            ("name", "NVIDIA GeForce RTX 5070 Ti"),
            ("sm", 0),
            ("sm", 100),
            ("warp", 16),
            ("bus_bits", 128),
            ("cc_major", 8),
            ("l2_bytes", 65 << 20),
            ("visible_bytes", 16 << 30),
            ("cuda_driver_api", 11000),
        ):
            with self.subTest(field=k):
                self.gpu = MockDriver()
                self.gpu.info[k] = val
                with self.assertRaises(ValueError):
                    self.simulate()
                self.assertEqual(self.gpu.launches, [])
                self.assertNotIn("cuDevicePrimaryCtxRetain", self.gpu.events)

    def test_memory_guard_releases_context(self):
        self.gpu.available = (2 << 30) - 1
        with self.assertRaisesRegex(ValueError, "free"):
            self.simulate()
        self.assertNotIn("cuMemAlloc_v2", self.gpu.events)
        self.assertEqual(
            self.gpu.events[-2:], ["cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"]
        )

    def test_execution_error_cleanup(self):
        self.gpu.fail = "cuEventSynchronize"
        with self.assertRaisesRegex(RuntimeError, "staged"):
            self.simulate()
        self.assertEqual(self.gpu.events.count("cuEventDestroy_v2"), 2)
        self.assertFalse(self.gpu.memory)
        self.assertEqual(self.gpu.events[-3], "cuModuleUnload")

    def test_ac_required_even_before_driver_init(self):
        with (
            patch.object(probe, "require_ac", side_effect=ValueError("battery")),
            self.assertRaisesRegex(ValueError, "battery"),
        ):
            probe.capture(self.gpu)
        self.assertFalse(self.gpu.events)

    def test_power_status_rejects_unknown_offline_and_failed_read(self):
        for ok, status in ((0, 1), (1, 255), (1, 0), (1, 1)):

            def report(buffer, ac=status, success=ok):
                buffer[0] = ac
                return success

            with patch.object(ct, "WinDLL") as mock:
                mock.return_value.GetSystemPowerStatus.side_effect = report
                if ok and status == 1:
                    probe.require_ac()
                else:
                    with self.assertRaisesRegex(ValueError, "AC power"):
                        probe.require_ac()

    def test_driver_version_is_optional_and_numeric_only(self):
        for text, expected in ((b"000.00", "000.00"), (b"untrusted text", None)):

            def version(buf, capacity, payload=text):
                self.assertLess(len(payload), capacity)
                buf.value = payload
                return 0

            with patch.object(ct, "WinDLL") as mock:
                lib = mock.return_value
                lib.nvmlInit_v2.return_value = 0
                lib.nvmlSystemGetDriverVersion.side_effect = version
                self.assertEqual(probe.driver_release(), expected)
                lib.nvmlShutdown.assert_called_once_with()

    def test_replay_keeps_higher_fitted_rate_visible(self):
        record = self.simulate()
        record["reference_mib_ms"]["768"] = [4.0] * 11
        _, _, bw, mean, _ = probe.derive(record)
        self.assertEqual(bw, 768 * 2**20 * 250)
        self.assertGreater(mean, bw)

    def test_cpu_replay_cli_only_rebuilds_the_two_yaml_files(self):
        record = self.simulate()
        record["private_extra"] = "must not enter YAML"
        machine, kit, *_ = probe.derive(record)
        self.assertNotIn("must not enter YAML", machine + kit)
        args = ["probe.py", "--replay", "probe.json", "--out", "mock-output"]
        saved = {}

        class Output(io.StringIO):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def close(self):
                if not self.closed:
                    saved[self.name] = self.getvalue()
                super().close()

        def write(path, mode, **kwargs):
            self.assertEqual(mode, "x")
            self.assertEqual(kwargs, {"encoding": "ascii", "newline": "\n"})
            return Output(path.name)

        with (
            patch("sys.argv", args),
            patch("sys.stdout", io.StringIO()),
            patch.object(Path, "mkdir"),
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "read_text", return_value=json.dumps(record)),
            patch.object(Path, "open", write),
        ):
            probe.main()
        self.assertEqual(saved, {f"{probe.MACHINE}.yaml": machine, "bandwidth.yaml": kit})

    def test_existing_output_stops_before_capture(self):
        args = ["probe.py", "--capture", "--out", "mock-output"]
        with (
            patch("sys.argv", args),
            patch.object(Path, "mkdir"),
            patch.object(Path, "exists", return_value=True),
            self.assertRaisesRegex(ValueError, "output exists"),
        ):
            probe.main()

    def test_missing_data_wrong_counts_and_guard_damage(self):
        for actual in (b"", b"no", b"ok!"):
            self.gpu.output = actual
            args = (probe.ADDR(0), probe.UINT(64), probe.UINT(0))
            with (
                patch.object(probe, "require_ac"),
                self.assertRaisesRegex(ValueError, "guard mismatch"),
                ExitStack() as stack,
            ):
                probe.timed(self.gpu, 0, "stream", 512, args, b"ok", stack)
            self.assertFalse(self.gpu.memory)

    def test_bad_event_duration_stops_immediately(self):
        for bad in (0.0, -1.0, math.nan, math.inf, 250.0):
            self.gpu = MockDriver()
            self.gpu.elapsed = bad
            with self.assertRaisesRegex(ValueError, "timing limits"):
                self.simulate()
            self.assertEqual(len(self.gpu.launches), 1)

    def test_replay_rejects_damaged_record(self):
        record = self.simulate()
        record["read_mib_ms"]["256"].pop()
        with self.assertRaisesRegex(ValueError, "sample count"):
            probe.derive(record)
        record = self.simulate()
        record["dense_ms"]["f16"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "dense_ms"):
            probe.derive(record)
        record = self.simulate()
        record["device"]["nvidia_driver"] = "unexpected text"
        with self.assertRaisesRegex(ValueError, "driver"):
            probe.derive(record)


if __name__ == "__main__":
    unittest.main()
