"""One independent Windows x64 Vulkan process per block, pinned to llama.cpp b13708.

'plan' and 'verify' are offline CPU operations. Only 'capture' launches the native
benchmark. Evidence directories are append-only at the block level. Python 3.10+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

RELEASE = "b13708"
COMMIT = "237d04487aef89b40e1b564bda5843308ac71b48"
EXE = "llama-batched-bench.exe"
EXE_SHA256 = "fdf855c3f9d0fb3893e7606591f20273af84df6bb30b3f256354419226afde94"
ZIP_SHA256 = "0a3da03bb171c3e587044b727765617c1822f0198318dd86b9f4476a761bb680"
GPU = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
DEVICE = "Vulkan0"
S, STEPS, WARM = 2304, 64, 32
# Grid values are (concurrency, prompt length), both axes disjoint between splits.
GRID = {
    "fit": ((4, 8, 16), (512, 1024, 2048)),
    "heldout": ((6, 10, 12, 14), (768, 1536)),
}
N_BLOCKS = {key: len(cs) * len(ps) for key, (cs, ps) in GRID.items()}
BATCH, UBATCH, THREADS = 2048, 512, 2
STATIC = {
    "n_batch": BATCH,
    "n_ubatch": UBATCH,
    "flash_attn": 1,
    "is_pp_shared": 0,
    "n_gpu_layers": 99,
    "n_threads": THREADS,
    "n_threads_batch": THREADS,
    "tg": STEPS,
}
METRICS = ("t_pp", "speed_pp", "t_tg", "speed_tg", "t", "speed")
INTS = {*STATIC, "n_kv_max", "n_kv", "pl", "pp"}
FIELDS = INTS.union(METRICS)


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def design(split: str, block: int):
    """One-based block numbers. Return prompt and concurrency lists in CLI order."""
    check(split in GRID, "invalid split")
    check(type(block) is int and 1 <= block <= N_BLOCKS[split], "invalid block")
    cs, ps = GRID[split]
    k = block - 1
    c, p = k % len(cs), (k // len(cs)) % len(ps)
    return (WARM, *ps[p:], *ps[:p]), cs[c:] + cs[:c]


def command(split: str, block: int) -> list[str]:
    pp, pl = design(split, block)
    return [
        EXE,
        "-m",
        "<model.gguf>",
        "--offline",
        "-dev",
        DEVICE,
        "-sm",
        "none",
        "-mg",
        "0",
        "-ngl",
        "99",
        "--fit",
        "off",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-kvo",
        "-no-kvu",
        "-t",
        str(THREADS),
        "-tb",
        str(THREADS),
        "--poll",
        "0",
        "--poll-batch",
        "0",
        "-c",
        str(S * max(pl)),
        "-b",
        str(BATCH),
        "-ub",
        str(UBATCH),
        "-npp",
        ",".join(map(str, pp)),
        "-npl",
        ",".join(map(str, pl)),
        "-ntg",
        str(STEPS),
        "--output-format",
        "jsonl",
        "--no-log-jsonl",
        "--log-verbosity",
        "5",
        "--no-log-timestamps",
        "--no-log-prefix",
        "--log-colors",
        "off",
    ]


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def number_record(line: bytes) -> dict:
    # Only numeric fields from the fixed upstream schema are safe to archive verbatim.
    try:
        row = json.loads(line.decode("ascii"), object_pairs_hook=unique_object)
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("invalid JSONL") from None
    check(type(row) is dict and row.keys() == FIELDS, "unexpected JSONL fields")
    check(all(type(row[k]) is int for k in INTS), "non-integer configuration")
    check(
        all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] > 0 for k in METRICS),
        "invalid duration or throughput",
    )
    return row


def parse_rows(stdout: bytes, split: str, block: int) -> list[dict]:
    pp, pl = design(split, block)
    expected = [(p, c) for p in pp for c in pl]
    rows = [number_record(line) for line in stdout.splitlines() if line.strip()]
    check([(x["pp"], x["pl"]) for x in rows] == expected, "wrong row count, shape or order")
    for row in rows:
        check(all(row[k] == v for k, v in STATIC.items()), "unexpected benchmark settings")
        c, p = row["pl"], row["pp"]
        check(row["n_kv_max"] == max(pl) * S and p + STEPS <= S, "bad capacity")
        check(row["n_kv"] == c * (p + STEPS), "unexpected KV token count")
        # b13708 prints binary32 time and speed independently, each with six decimals.
        for phase, count in (("_pp", c * p), ("_tg", c * STEPS), ("", c * (p + STEPS))):
            seconds, speed = row["t" + phase], row["speed" + phase]
            tol = 1e-6 * count + 0.51e-6 * (seconds + speed)
            check(abs(seconds * speed - count) <= tol, "inconsistent duration and throughput")
        check(
            abs(row["t_pp"] + row["t_tg"] - row["t"]) <= 1.6e-6 + 2e-7 * row["t"],
            "inconsistent aggregate time",
        )
    return rows


def measurements(rows: list[dict]):
    """Yield (concurrency, input length, seconds per synchronized batch step)."""
    for row in rows:
        if row["pp"] != WARM:
            yield row["pl"], row["pp"], row["t_tg"] / STEPS


# Keep typed log fragments only. Never persist a command path, UUID/PCI id,
# user directory, free-form GGUF metadata or the full native stderr.
DEVICE_LINE = f"using device {DEVICE} ({GPU})"
# The input table is host-mapped by design (llama-model.cpp). Accept this
# exact diagnostic from the pilot only with the corresponding input buffer.
INPUT_MAP = (
    "done_getting_tensors: tensor 'token_embd.weight' (f16) (and 0 others) "
    "cannot be used with preferred buffer type Vulkan_Host, using CPU instead"
)
KV_FORMAT = re.compile(
    r"\bsize\s*=\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,\s*(\d+)/(\d+) seqs\), "
    r"K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB$"
)
BUFFER = re.compile(r"\b([\w.-]+)\s+(model|KV|compute|output) buffer size\s*=\s*([\d.]+) MiB$")
ASSIGN = re.compile(r"\blayer\s+(\d+) assigned to device (\w+), is_swa = (\d+)$")
COUNT = re.compile(r"\boffloaded (\d+)/(\d+) layers to GPU$")
WEIGHT = re.compile(r"- type\s+(\w+):\s+(\d+) tensors$")
PERF = re.compile(r"\b(prompt eval|eval|total) time\s*=\s*[\d.]+ ms /\s*(\d+) (tokens|runs)\b")
GRAPH = re.compile(
    r"\b(?:graphs reused\s*=\s*\d+|graph reallocs\s*=\s*\d+\s*/\s*\d+|"
    r"graph(?: \(pp bs=\d+, tg bs=\d+\))?: nodes = [\d /]+, splits = [\d /]+,"
    r" input objects = [\d /]+, input tensors = [\d /]+)"
)
BAD_EXECUTION = re.compile(
    r"fall(?:ing)? back to (?:the )?(?:cpu|host)|fallback to (?:cpu|host)|"
    r"cannot be used with preferred buffer type Vulkan|"
    r"device lost|device fault|out of (?:device )?memory|"
    r"disabling flash attention|flash attention disabled|flash attention not supported|"
    r"failed to (?:allocate|initialize|compute|decode|find a memory slot)|"
    r"using host copies|reverting to (?:cpu|host)|partial load",
    re.IGNORECASE,
)


def evidence(stderr: bytes, split: str) -> bytes:
    """Require one unambiguous engine, model, layer map and KV allocation."""
    cs, ps = GRID[split]
    cmax = max(cs)
    # In this build each synchronized multi-token invocation counts as prompt
    # evaluation. perf_get_data() floors BOTH counters at 1 for display.
    multi = 16 + sum(cs) * sum(p + STEPS for p in (WARM, *ps))
    expected_perf = {
        "prompt eval": (multi, "tokens"),
        "eval": (1, "runs"),
        "total": (multi + 1, "tokens"),
    }
    perf = {}
    expected = {
        "arch": "qwen3",
        "file type": "F16",
        "n_layer": "28",
        "n_vocab": "151936",
        "n_embd": "1024",
        "n_head": "16",
        "n_head_kv": "8",
        "n_embd_head_k": "128",
        "n_embd_head_v": "128",
        "n_seq_max": str(cmax),
        "n_ctx": str(S * cmax),
        "n_ctx_seq": str(S),
        "n_batch": str(BATCH),
        "n_ubatch": str(UBATCH),
        "causal_attn": "1",
        "flash_attn": "enabled",
        "kv_unified": "false",
        "no_alloc": "0",
    }
    setting = re.compile(r"\b(" + "|".join(expected) + r")\s*=\s*(\S+)$")
    selected = assigned = kv_details = summary = 0
    mapped = []
    seen, types, logs = set(), set(), []
    buffers = {"KV": [], "model": [], "compute": [], "output": []}
    # Qwen3: 28 layers, 8 KV heads, 128 elements/head, 2 bytes/element.
    half_mib = S * cmax * 28 * 8 * 128 * 2 / (1024**2)
    for raw in stderr.decode("utf-8", "replace").splitlines():
        line = raw.rstrip()
        if line == INPUT_MAP:
            check(INPUT_MAP not in logs, "duplicate embedding diagnostic")
            logs.append(INPUT_MAP)
            continue
        check(
            not BAD_EXECUTION.search(line) and "using CPU instead" not in line,
            "backend failure, fallback or partial load",
        )
        if "using device " in line:
            desc = line[line.index("using device ") :]
            check(desc == DEVICE_LINE or desc.startswith(DEVICE_LINE + " "), "unexpected GPU")
            selected += 1
            logs.append(DEVICE_LINE)
        elif m := setting.search(line):
            key, value = m.groups()
            check(key not in seen and expected[key] == value, f"unexpected or duplicate {key}")
            seen.add(key)
            logs.append(m.group())
        elif m := ASSIGN.search(line):
            layer, device, swa = m.groups()
            check((int(layer), device, swa) == (assigned, DEVICE, "0"), "wrong layer placement")
            assigned += 1
            logs.append(m.group())
        elif m := COUNT.search(line):
            check(m.groups() == ("29", "29"), "incomplete GPU offload")
            summary += 1
            logs.append(m.group())
        elif m := WEIGHT.search(line):
            check(m[1] in ("f16", "f32") and int(m[2]) > 0, "unexpected weight type")
            types.add(m[1])
            logs.append(m.group())
        elif m := PERF.search(line):
            check(m[1] not in perf, "duplicate engine counter")
            perf[m[1]] = (int(m[2]), m[3])
            logs.append(m.group())
        elif m := GRAPH.search(line):
            logs.append(m.group())
        elif m := BUFFER.search(line):
            name, kind, size = m.groups()
            if name == DEVICE:
                buffers[kind].append(float(size))
            else:
                if kind == "model":
                    mapped.append((name, float(size)))
                check(
                    name in {"CPU", "CPU_Mapped", "Vulkan_Host", "CPU_REPACK"} and kind != "KV",
                    "non-target device or host KV buffer",
                )
            logs.append(m.group())
        elif m := KV_FORMAT.search(line):
            total, cells, layers, seqs, streams, ktype, kmib, vtype, vmib = m.groups()
            check(
                (int(cells), int(layers), int(seqs), int(streams)) == (S, 28, cmax, cmax),
                "unexpected KV geometry",
            )
            check(
                ktype == vtype == "f16"
                and float(kmib) == float(vmib) == half_mib
                and float(total) == 2 * half_mib,
                "unexpected KV format or size",
            )
            kv_details += 1
            logs.append(m.group())
    check(
        not (expected.keys() - seen), "missing fields: " + ", ".join(sorted(expected.keys() - seen))
    )
    check(selected == summary == kv_details == 1, "missing or duplicate device/offload/KV evidence")
    check(assigned == 29, "missing layer assignments (requires verbosity 5)")
    check(perf == expected_perf, "unexpected batched vs single-token execution counters")
    check("f16" in types, "missing F16 tensors")
    if INPUT_MAP in logs:
        embedding_mib = 151936 * 1024 * 2 / (1024**2)
        check(mapped == [("CPU_Mapped", embedding_mib)], "host input shape mismatch")
    check(sum(buffers["model"]) > 0 and sum(buffers["compute"]) > 0, "missing target buffers")
    check(math.isclose(sum(buffers["KV"]), 2 * half_mib, abs_tol=0.02), "bad GPU KV allocation")
    return ("\n".join(logs) + "\n").encode("ascii")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return digest_stream(stream)


def digest_stream(stream) -> str:
    h = hashlib.sha256()
    while chunk := stream.read(4 << 20):
        h.update(chunk)
    return h.hexdigest()


def verify_bundle(archive: Path, bench: Path) -> dict[str, str]:
    """Pin the release and all extracted DLLs, including the benchmark implementation."""
    check(bench.name.lower() == EXE, "not the pinned benchmark")
    check(digest(archive) == ZIP_SHA256, "unexpected archive SHA-256")
    hashes = {}
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            name = PurePosixPath(member.filename).name.lower()
            if name == EXE or name.endswith(".dll"):
                check(name not in hashes, "duplicate DLL or launcher")
                with z.open(member) as stream:
                    hashes[name] = digest_stream(stream)
    check(
        hashes.get(EXE) == EXE_SHA256
        and {
            "llama.dll",
            "ggml.dll",
            "ggml-base.dll",
            "ggml-vulkan.dll",
            "llama-batched-bench-impl.dll",
            "llama-common.dll",
        }
        <= hashes.keys(),
        "incomplete archive or wrong release",
    )
    actual = {
        file.name.lower(): file
        for file in bench.parent.iterdir()
        if file.name.lower() == EXE or file.suffix.lower() == ".dll"
    }
    check(actual.keys() == hashes.keys(), "DLL set differs from the official bundle")
    for name, expected in hashes.items():
        check(digest(actual[name]) == expected, "EXE or DLL differs from the official bundle")
    return hashes


def child_env(source: dict[str, str], folder: Path) -> dict[str, str]:
    # Do not inherit LLAMA_ARG_*, GGML_*, VK_*, HF_*, prompts or shell configuration.
    allowed = {
        "SYSTEMROOT",
        "WINDIR",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
        "TEMP",
        "TMP",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
    }
    env = {k.upper(): v for k, v in source.items() if k.upper() in allowed}
    check(bool(env.get("SYSTEMROOT")), "SYSTEMROOT is missing")
    env["PATH"] = f"{folder};{env['SYSTEMROOT']}\\System32"
    return env


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, data):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(data, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")


def provenance(split: str, block: int, model_hash: str):
    check(re.fullmatch("[0-9a-f]{64}", model_hash) is not None, "expected lowercase GGUF SHA-256")
    return {
        "schema": 1,
        "release": RELEASE,
        "commit": COMMIT,
        "gpu": GPU,
        "archive_sha256": ZIP_SHA256,
        "exe_sha256": EXE_SHA256,
        "model_sha256": model_hash,
        "split": split,
        "block": block,
        "argv": command(split, block),
        "token_source": "native std::rand() % n_vocab, no input text, no sampler",
        "tpot_unit": "seconds per synchronized decode step (t_tg / tg)",
        "pp_excluded": WARM,
        "native_warmup": 16,
    }


def capture(
    bench: Path,
    bundle: Path,
    model: Path,
    model_hash: str,
    out: Path,
    split: str,
    block: int,
    *,
    launcher=None,
):
    """Run the official CLI once and never silently overwrite/retry a block."""
    check(sys.platform == "win32" and sys.maxsize > 2**32, "native Windows x64 only")
    meta = provenance(split, block, model_hash)
    dest = out / f"{split}-{block:02d}"
    check(not dest.exists(), "output block already exists")
    bench, bundle, model = (p.resolve(strict=True) for p in (bench, bundle, model))
    check(
        model.suffix.lower() == ".gguf" and digest(model) == model_hash, "unexpected GGUF SHA-256"
    )
    meta["installed_sha256"] = verify_bundle(bundle, bench)
    argv = list(meta["argv"])
    argv[0], argv[2] = str(bench), str(model)
    env = child_env(os.environ, bench.parent)
    dest.mkdir(parents=True, exist_ok=False)
    meta.update(started_utc=utc(), status="incomplete")
    try:
        result = (launcher or subprocess.run)(
            argv,
            cwd=bench.parent,
            env=env,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=150,
            shell=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        meta["returncode"] = result.returncode
        meta["finished_utc"] = utc()
        # Preserve numeric timings on an engine-evidence mismatch, but never score them.
        rows = parse_rows(result.stdout, split, block)
        raw = dest / "raw.jsonl"
        raw.write_bytes(result.stdout)
        meta["raw_sha256"] = digest(raw)
        log = dest / "engine.log"
        log.write_bytes(evidence(result.stderr, split))
        meta["log_sha256"] = digest(log)
        check(result.returncode == 0, "benchmark failed")
        meta["rows"] = len(rows)
        meta["status"] = "verified"
    finally:
        write_json(dest / "meta.json", meta)


def read_block(out: Path, split: str, block: int, model_hash: str):
    """Recheck one saved block offline and return the complete rows, including warm-ups."""
    expected = provenance(split, block, model_hash)
    dest = out / f"{split}-{block:02d}"
    meta = json.loads((dest / "meta.json").read_bytes(), object_pairs_hook=unique_object)
    check(meta.get("status") == "verified" and meta.get("returncode") == 0, "unverified block")
    check(all(meta.get(k) == v for k, v in expected.items()), "different setup or schedule")
    check(meta.get("installed_sha256", {}).get(EXE) == EXE_SHA256, "missing launcher evidence")
    raw, log = (dest / "raw.jsonl").read_bytes(), (dest / "engine.log").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == meta.get("raw_sha256"), "unexpected raw digest")
    check(hashlib.sha256(log).hexdigest() == meta.get("log_sha256"), "unexpected log digest")
    check(evidence(log, split) == log, "engine evidence mismatch")
    rows = parse_rows(raw, split, block)
    check(meta.get("rows") == len(rows), "row count differs from manifest")
    return rows


def observations(out: Path, split: str, model_hash: str) -> dict:
    """Replay exactly one split. Keep launch order and individual observations."""
    cs, ps = GRID[split]
    samples = {(c, p): [] for c in cs for p in ps}
    for block in range(1, N_BLOCKS[split] + 1):
        for c, p, seconds in measurements(read_block(out, split, block, model_hash)):
            samples[c, p].append(seconds)
    check(all(len(ts) == N_BLOCKS[split] for ts in samples.values()), "incomplete split")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for action in ("plan", "verify", "capture"):
        sub = modes.add_parser(action)
        sub.add_argument("--split", choices=GRID, required=True)
        if action != "plan":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--model-sha256", required=True, type=str.lower)
        if action == "capture":
            sub.add_argument("--block", type=int, required=True)
            for key in ("bench", "bundle", "model"):
                sub.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "plan":
        for b in range(1, N_BLOCKS[args.split] + 1):
            print(f"{args.split}-{b:02d}", *command(args.split, b))
    elif args.mode == "verify":
        samples = observations(args.out, args.split, args.model_sha256)
        print(f"{args.split}: {len(samples)} shapes x {N_BLOCKS[args.split]} launches validated")
    else:
        capture(
            args.bench, args.bundle, args.model, args.model_sha256, args.out, args.split, args.block
        )
        read_block(args.out, args.split, args.block, args.model_sha256)
        print(f"{args.split}-{args.block:02d}: validated")


if __name__ == "__main__":
    main()
