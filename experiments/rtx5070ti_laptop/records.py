"""Assemble or check a self-contained series. The pilot never enters these splits."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import collect
import observe

# Digest of the (launcher + DLL) manifest checked against the published ZIP at launch.
MANIFEST = "cdb77bad685e9276d4cbc7d980e2aa979bf363fe6cb37aec9cf4340a483d3fb9"
FREEZE = datetime.fromisoformat("2026-12-27T06:45:19+00:00")


def stamp(text):
    when = datetime.fromisoformat(text)
    collect.check(when.tzinfo == timezone.utc, "timestamps must be in UTC")
    return when


def inspect_capture(data):
    manifest = json.dumps(data["meta"]["installed_sha256"], sort_keys=True, separators=(",", ":"))
    collect.check(hashlib.sha256(manifest.encode()).hexdigest() == MANIFEST, "wrong DLL set")
    lines = data["engine"].splitlines()
    weights = sorted((m[1], int(m[2])) for s in lines if (m := collect.WEIGHT.search(s)))
    collect.check(weights == [("f16", 197), ("f32", 113)], "tensor counts")
    maps = [
        (m[1], float(m[3])) for s in lines if (m := collect.BUFFER.search(s)) and m[2] == "model"
    ]
    collect.check(sorted(maps) == [("CPU_Mapped", 296.75), ("Vulkan0", 1137.0)], "model buffers")
    collect.check(lines.count(collect.INPUT_MAP) == 1, "expected one mapped embedding")


def sensors(text):
    stream = csv.DictReader(io.StringIO(text))
    collect.check(tuple(stream.fieldnames or []) == observe.FIELDS, "sensor columns")
    values = []
    for line in stream:
        collect.check(None not in line, "unlabelled telemetry")
        tick = stamp(line["utc"])
        row = (tick, *(int(line[key]) for key in observe.FIELDS[1:]))
        collect.check(0 < row[1] < 78 and row[2] > 0 and 0 <= row[3] <= 100, "sensor range")
        collect.check(not values or values[-1][0] < tick, "telemetry order")
        values.append(row)
    collect.check(len(values) >= 2 and observe.start_allowed(values[0]), "initial conditions")
    return values


def encode(split, source, output):
    """Only the four typed, reviewed outputs. No console dumps or paths."""
    chunks = []
    for n in range(1, collect.N_BLOCKS[split] + 1):
        d = source / f"{split}-{n:02d}"
        collect.read_block(source, split, n, observe.MODEL)
        record = {
            "meta": json.loads((d / "meta.json").read_bytes()),
            "stdout": (d / "raw.jsonl").read_bytes().decode("ascii"),
            "engine": (d / "engine.log").read_bytes().decode("ascii"),
            "sensors": (d / "sensors.csv").read_bytes().decode("ascii"),
        }
        inspect_capture(record)
        sensors(record["sensors"])
        chunks.append(json.dumps(record, separators=(",", ":"), allow_nan=False))
    with output.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(chunks) + "\n")


def read(path, split):
    lines = path.read_text(encoding="ascii").splitlines()
    collect.check(len(lines) == collect.N_BLOCKS[split], "incomplete series")
    timeline = []
    previous_stop = None
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for n, line in enumerate(lines, start=1):
            data = json.loads(line, object_pairs_hook=collect.unique_object)
            collect.check(set(data) == {"meta", "stdout", "engine", "sensors"}, "wrong fields")
            rows = sensors(data["sensors"])
            meta = data["meta"]
            inspect_capture(data)
            start = stamp(meta["started_utc"])
            stop = stamp(meta["finished_utc"])
            collect.check(previous_stop is None or previous_stop <= start, "overlap between blocks")
            collect.check(stop < FREEZE if split == "fit" else start > FREEZE, "freeze order")
            previous_stop = stop
            collect.check(start <= rows[0][0] < rows[-1][0] <= stop, "measurements outside block")
            collect.check(0 < (stop - start).total_seconds() < 152, "clock")
            timeline.append(rows)
            d = root / f"{split}-{n:02d}"
            d.mkdir()
            collect.write_json(d / "meta.json", meta)
            (d / "raw.jsonl").write_bytes(data["stdout"].encode("ascii"))
            (d / "engine.log").write_bytes(data["engine"].encode("ascii"))
        result = collect.observations(root, split, observe.MODEL)
    return result, timeline


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=collect.GRID)
    cli.add_argument("file", type=Path)
    cli.add_argument("--from-blocks", type=Path)
    args = cli.parse_args()
    if args.from_blocks:
        encode(args.split, args.from_blocks, args.file)
    data, timeline = read(args.file, args.split)
    samples = [r for group in timeline for r in group]
    print(f"{len(data)} shapes, {len(timeline)} processes, {sum(map(len, data.values()))} rows")
    print(f"max {max(r[1] for r in samples)} C, min {min(r[2] for r in samples)} MiB free")


if __name__ == "__main__":
    main()
