"""Synthetic fixtures only. No benchmark, driver, network or real GGUF required."""

import itertools
import json
import struct
import sys
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect as c  # noqa: E402

# Independent fixture dimensions. Do not derive these from the collector.
AXES = {
    "fit": ((4, 8, 16), (512, 1024, 2048), 36864, 4032),
    "heldout": ((6, 10, 12, 14), (768, 1536), 32256, 3528),
}


def f32(number):
    return struct.unpack("<f", struct.pack("<f", number))[0]


def fixture_rows(split, block):
    cs, ps, capacity, _ = AXES[split]
    width = len(cs)
    result = []
    for i in [-1, *range(len(ps))]:
        p = 32 if i < 0 else ps[(i + (block - 1) // width) % len(ps)]
        for j in range(width):
            n = cs[(j + block - 1) % width]
            a = f32((997 + p * n * 57 + block) / 1e6)
            b = f32((8321 + n * 2789 + block + 2 * p) * 64 / 1e6)
            total = f32(a + b)
            result.append(
                {
                    "n_kv_max": capacity,
                    "n_batch": 2048,
                    "n_ubatch": 512,
                    "flash_attn": 1,
                    "is_pp_shared": 0,
                    "n_gpu_layers": 99,
                    "n_threads": 2,
                    "n_threads_batch": 2,
                    "pp": p,
                    "tg": 64,
                    "pl": n,
                    "n_kv": n * (p + 64),
                    "t_pp": round(a, 6),
                    "t_tg": round(b, 6),
                    "t": round(total, 6),
                    "speed_pp": round(f32(p * n / a), 6),
                    "speed_tg": round(f32(n * 64 / b), 6),
                    "speed": round(f32(n * (p + 64) / total), 6),
                }
            )
    return result


def to_lines(rows):
    return ("\r\n".join(json.dumps(r) for r in rows) + "\r\n\r\n").encode("ascii")


def fixture_log(split):
    cs, _, capacity, mib = AXES[split]
    n = max(cs)
    multi = 108432 if split == "fit" else 106192
    rows = [
        r"loader: D:\SYNTHETIC_PRIVATE_MARKER\some-folder\example.gguf",
        "llama_model_load: using device Vulkan0 (NVIDIA GeForce RTX 5070 Ti Laptop GPU) "
        "(SYNTHETIC_PRIVATE_MARKER) - 11000 MiB free",
        "ggml_vulkan: 1 = SYNTHETIC_PRIVATE_MARKER (Intel graphics)",
        "llama_model_loader: - type  f32:  113 tensors",
        "llama_model_loader: - type  f16:  197 tensors",
        "print_info: file type   = F16",
        "print_info: arch   = qwen3",
        "print_info: n_embd = 1024",
        "print_info: n_layer = 28",
        "print_info: n_head = 16",
        "print_info: n_head_kv = 8",
        "print_info: n_embd_head_k = 128",
        "print_info: n_embd_head_v = 128",
        "print_info: n_vocab = 151936",
        "print_info: no_alloc = 0",
        *[f"load_tensors: layer {i:3d} assigned to device Vulkan0, is_swa = 0" for i in range(29)],
        "load_tensors: offloading 27 repeating layers to GPU",
        "load_tensors: offloaded 29/29 layers to GPU",
        "load_tensors: CPU_Mapped model buffer size = 296.75 MiB",
        "load_tensors:      Vulkan0 model buffer size = 1137.00 MiB",
        f"llama_context: n_seq_max        = {n}",
        f"llama_context: n_ctx            = {capacity}",
        "llama_context: n_ctx_seq        = 2304",
        "llama_context: n_batch = 2048",
        "llama_context: n_ubatch = 512",
        "llama_context: flash_attn       = enabled",
        "llama_context: kv_unified = false",
        "llama_context: causal_attn = 1",
        "llama_context: n_ctx_seq (2304) < n_ctx_train (32768)",
        "llama_context: Vulkan_Host  output buffer size =  9.27 MiB",
        f"llama_kv_cache:    Vulkan0 KV buffer size = {mib:.2f} MiB",
        f"llama_kv_cache: size = {mib:.2f} MiB (  2304 cells,  28 layers, "
        f"{n}/{n} seqs), K (f16): {mib / 2:.2f} MiB, V (f16): {mib / 2:.2f} MiB",
        "sched_reserve:     Vulkan0 compute buffer size = 129.75 MiB",
        "sched_reserve: Vulkan_Host compute buffer size =   2.02 MiB",
        "sched_reserve: graph (pp bs=512, tg bs=16): nodes = 925 / 904, splits = 2 / 2, "
        "input objects = 5 / 5, input tensors = 7 / 7",
        f"llama_perf_context_print: prompt eval time =   3300.50 ms / {multi} tokens (extra)",
        "llama_perf_context_print:        eval time =      0.00 ms /     1 runs   (extra)",
        f"llama_perf_context_print:       total time =   6000.75 ms / {multi + 1} tokens",
        "llama_perf_context_print:    graphs reused =        752",
        "llama_perf_context_print: graph reallocs = 0 / 7  (same size) / (changed size)",
    ]
    return ("\n".join(rows) + "\n").encode("ascii")


class NoNativeCalls(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.run = self.stack.enter_context(patch.object(c.subprocess, "run"))
        self.run.side_effect = AssertionError("a real process is never allowed in tests")


class Design(NoNativeCalls):
    def test_every_rank_balanced(self):
        self.assertEqual(c.N_BLOCKS, {"fit": 9, "heldout": 8})
        self.assertTrue(set(AXES["fit"][0]).isdisjoint(AXES["heldout"][0]))
        self.assertTrue(set(AXES["fit"][1]).isdisjoint(AXES["heldout"][1]))
        for split, (cs, ps, capacity, _) in AXES.items():
            points = set(itertools.product(cs, ps))
            by_rank = [[] for _ in points]
            for block in range(1, len(points) + 1):
                argv = c.command(split, block)
                for flag, value in (
                    ("-dev", "Vulkan0"),
                    ("-sm", "none"),
                    ("-fa", "on"),
                    ("-c", str(capacity)),
                    ("-ngl", "99"),
                    ("-ntg", "64"),
                    ("--output-format", "jsonl"),
                    ("--fit", "off"),
                    ("-ctk", "f16"),
                    ("-ctv", "f16"),
                ):
                    self.assertEqual(argv[argv.index(flag) + 1], value)
                for flag in ("-pps", "-tgs", "-p", "--prompt", "-f", "--file"):
                    self.assertNotIn(flag, argv)
                for flag in ("--offline", "-kvo", "-no-kvu", "--no-log-jsonl"):
                    self.assertIn(flag, argv)
                rows = c.parse_rows(to_lines(fixture_rows(split, block)), split, block)
                self.assertEqual([x["pp"] for x in rows[: len(cs)]], [32] * len(cs))
                self.assertEqual(len(rows), 12)
                readings = list(c.measurements(rows))
                self.assertEqual(len(readings), len(points))
                self.assertEqual({(n, p) for n, p, _ in readings}, points)
                for rank, (n, p, seconds) in enumerate(readings):
                    self.assertEqual(seconds, rows[rank + len(cs)]["t_tg"] / 64)
                    by_rank[rank].append((n, p))
            for rank in by_rank:
                self.assertEqual(set(rank), points)

    def test_invalid_block(self):
        for split, b in [("holdout", 1), ("heldout", 9), ("fit", 0), ("fit", 10), ("fit", True)]:
            with self.assertRaises(ValueError):
                c.command(split, b)

    def test_bad_rows(self):
        rows = fixture_rows("fit", 1)
        raw = to_lines(rows)
        invalid = [
            to_lines(rows[1:]),
            to_lines(rows[::-1]),
            to_lines(rows + rows[-1:]),
            raw.replace(b'"pl": 4', b'"pl": 4, "pl": 4', 1),
            raw.replace(b'"pp": 32', b'"pp": 32.0', 1),
            raw + b'{"private":"SYNTHETIC_PRIVATE_MARKER"}\n',
        ]
        for key, value in [
            ("n_kv_max", 32256),
            ("is_pp_shared", 1),
            ("tg", 65),
            ("flash_attn", True),
            ("n_kv", 12),
            ("n_gpu_layers", 28),
            ("speed_tg", 1),
            ("t", 1.0),
            ("t_pp", -1),
            ("speed", 0),
            ("speed_pp", float("nan")),
            ("t_tg", float("inf")),
        ]:
            invalid.append(to_lines([{**rows[0], key: value}, *rows[1:]]))
        for sample in invalid:
            with self.assertRaises(ValueError):
                c.parse_rows(sample, "fit", 1)

    def test_sanitized_engine_evidence(self):
        for split in AXES:
            log = c.evidence(fixture_log(split), split)
            self.assertEqual(c.evidence(log, split), log)
            self.assertNotIn(b"SYNTHETIC_PRIVATE_MARKER", log)
            self.assertNotIn(b"\\", log)
            self.assertEqual(log.count(b"assigned to device Vulkan0"), 29)

    def test_host_input_only(self):
        notice = (c.INPUT_MAP + "\n").encode("ascii")
        data = fixture_log("fit") + notice
        log = c.evidence(data, "fit")
        self.assertIn(notice, log)
        self.assertEqual(c.evidence(log, "fit"), log)
        for bad in (
            data.replace(b"token_embd", b"blk.0.k_proj"),
            data.replace(b"and 0 others", b"and 1 others"),
            data.replace(b"Vulkan_Host, using", b"Vulkan0, using"),
            data.replace(b"296.75 MiB", b"308.25 MiB"),
            data + notice,
        ):
            with self.assertRaises(ValueError):
                c.evidence(bad, "fit")

    def test_reject_fallback_or_contradiction(self):
        raw = fixture_log("fit")
        cases = [
            (b"using device Vulkan0", b"using device Vulkan1"),
            (b"Ti Laptop", b"Ti Desktop"),
            (b"29/29", b"28/29"),
            (b"layer   8 assigned to device Vulkan0", b"layer   8 assigned to device CPU"),
            (b"layer   1 assigned", b"layer   1 missing"),
            (b"layer  28 assigned to device Vulkan0", b"layer  28 assigned to device Vulkan1"),
            (b"Vulkan0 KV buffer", b"CPU KV buffer"),
            (b"Vulkan0 model", b"CPU model"),
            (b"Vulkan0 compute", b"Vulkan1 compute"),
            (b"= F16", b"= BF16"),
            (b"f16:  197", b"q8_0:  197"),
            (b"K (f16)", b"K (q8_0)"),
            (b"V (f16)", b"V (bf16)"),
            (b"= enabled", b"= disabled"),
            (b"kv_unified = false", b"kv_unified = true"),
            (b"16/16 seqs", b"16/1 seqs"),
            (b"2304 cells", b"2303 cells"),
            (b"151936", b"150000"),
            (b"28 layers", b"27 layers"),
            (b" 1 runs", b" 7168 runs"),
            (b"108432 tokens", b"101264 tokens"),
            (b"108433 tokens", b"108432 tokens"),
        ]
        for before, after in cases:
            with self.subTest(before=before, after=after):
                self.assertIn(before, raw)
                with self.assertRaises(ValueError):
                    c.evidence(raw.replace(before, after, 1), "fit")
        for extra in [
            b"using device Vulkan1 (another GPU)",
            b"falling back to CPU",
            b"flash_attn = disabled",
            b"offloaded 12/29 layers to GPU",
            b"ggml_vulkan: device lost",
            b"CPU KV buffer size = 3.00 MiB",
        ]:
            with self.assertRaises(ValueError):
                c.evidence(raw + extra + b"\n", "fit")
        with self.assertRaises(ValueError):
            c.evidence(raw, "heldout")


class Replay(NoNativeCalls):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        super().setUp()
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=HERE)))
        self.out = root / "output"
        folder = root / "SYNTHETIC_PRIVATE_MARKER"
        folder.mkdir()
        self.bench = folder / c.EXE
        self.model = folder / "dummy.gguf"
        self.model.write_bytes(b"inert GGUF placeholder")
        self.hash = c.digest(self.model)
        self.bundle = root / "dummy.zip"
        with zipfile.ZipFile(self.bundle, "w") as archive:
            for name in [
                c.EXE,
                "llama-batched-bench-impl.dll",
                "llama-common.dll",
                "ggml.dll",
                "llama.dll",
                "ggml-base.dll",
                "ggml-vulkan.dll",
                "ggml-cpu-test.dll",
            ]:
                data = ("inert mock file " + name).encode("ascii")
                (folder / name).write_bytes(data)
                archive.writestr(name, data)
        self.stack.enter_context(patch.object(c, "EXE_SHA256", c.digest(self.bench)))
        self.stack.enter_context(patch.object(c, "ZIP_SHA256", c.digest(self.bundle)))
        self.stack.enter_context(patch.object(c.sys, "platform", "win32"))
        self.stack.enter_context(patch.object(c.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.stack.enter_context(
            patch.dict(
                c.os.environ,
                {
                    "SYSTEMROOT": "x",
                    "LLAMA_ARG_PROMPT": "omit",
                    "GGML_BACKEND_PATH": "omit",
                    "VK_ICD_FILENAMES": "omit",
                    "HF_TOKEN": "omit",
                },
                clear=True,
            )
        )

    def fake(self, split="fit", block=1, error=False):
        stdout = to_lines(fixture_rows(split, block))
        log = fixture_log(split)
        if error:
            log += b"falling back to CPU\n"
        self.run.side_effect = None
        self.run.return_value = c.subprocess.CompletedProcess([], 0, stdout=stdout, stderr=log)
        c.capture(self.bench, self.bundle, self.model, self.hash, self.out, split, block)
        _, kwargs = self.run.call_args
        self.assertEqual(kwargs["stdin"], c.subprocess.DEVNULL)
        self.assertFalse(kwargs["shell"])
        self.assertEqual(set(kwargs["env"]), {"SYSTEMROOT", "PATH"})
        dest = self.out / f"{split}-{block:02d}"
        self.assertEqual((dest / "raw.jsonl").read_bytes(), stdout)
        for path in dest.iterdir():
            self.assertNotIn(b"SYNTHETIC_PRIVATE_MARKER", path.read_bytes())

    def test_one_process_per_block_and_split_isolation(self):
        for b in range(1, 10):
            self.fake("fit", b)
        self.assertEqual(self.run.call_count, 9)
        samples = c.observations(self.out, "fit", self.hash)
        self.assertEqual(set(samples), set(itertools.product(AXES["fit"][0], AXES["fit"][1])))
        self.assertTrue(all(len(values) == 9 for values in samples.values()))
        self.assertTrue(all(len(set(values)) == 9 for values in samples.values()))
        self.assertFalse((self.out / "heldout-01").exists())
        for b in range(1, 9):
            self.fake("heldout", b)
        self.assertEqual(self.run.call_count, 17)
        self.assertEqual(len(c.observations(self.out, "heldout", self.hash)), 8)

    def test_repeat_refused_and_raw_integrity(self):
        self.fake()
        with self.assertRaises(ValueError):
            self.fake()
        self.assertEqual(self.run.call_count, 1)
        with self.assertRaises(ValueError):
            c.read_block(self.out, "fit", 1, "0" * 64)
        for name in ("engine.log", "raw.jsonl"):
            path = self.out / "fit-01" / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                c.read_block(self.out, "fit", 1, self.hash)
            path.write_bytes(original)

    def test_failed_evidence_preserves_numeric_rows_without_scoring(self):
        with self.assertRaises(ValueError):
            self.fake(error=True)
        dest = self.out / "fit-01"
        self.assertEqual(json.loads((dest / "meta.json").read_bytes())["status"], "incomplete")
        self.assertEqual((dest / "raw.jsonl").read_bytes(), to_lines(fixture_rows("fit", 1)))
        with self.assertRaises(ValueError):
            c.read_block(self.out, "fit", 1, self.hash)

    def test_reject_wrong_files_before_launch(self):
        with self.assertRaises(ValueError):
            c.capture(self.bench, self.bundle, self.model, "f" * 64, self.out, "fit", 1)
        (self.bench.parent / "llama-batched-bench-impl.dll").write_bytes(b"different")
        with self.assertRaises(ValueError):
            c.capture(self.bench, self.bundle, self.model, self.hash, self.out, "fit", 1)
        self.run.assert_not_called()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
