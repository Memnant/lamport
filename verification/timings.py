"""Read the retained Criterion samples and reproduce the local comparison."""
import argparse
import json
import math
import statistics
from pathlib import Path

SIDES = ("old", "new", "new", "old") * 2
CASES = (
    "search/dense-405b-h100x64",
    "search/dense-405b-sn40l-64",
    "search/moe-1t-h100x1024",
    "step/dense-70b-corsair",
    "step/dense-70b-per-layer",
    "step/deepseek-v3-ep-sn40l",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract(root):
    for run, side in enumerate(SIDES, 1):
        for name in CASES:
            d = root / f"{run}-{side}" / name.replace("/", "_") / "new"
            if read(d / "benchmark.json")["full_id"] != name:
                raise ValueError(f"wrong case in {d}")
            sample = read(d / "sample.json")
            slope = read(d / "estimates.json")["slope"]
            yield dict(run=run, side=side, case=name, sample=sample, slope=slope)


def slopes(rows):
    if len(rows) != len(CASES) * len(SIDES):
        raise ValueError("expected one record per run and case")
    values = {name: {"old": [], "new": []} for name in CASES}
    for index, row in enumerate(rows):
        batch, case = divmod(index, len(CASES))
        name, side = CASES[case], SIDES[batch]
        if (row["run"], row["case"], row["side"]) != (batch + 1, name, side):
            raise ValueError("bad key or order")
        data, estimate = row["sample"], row["slope"]
        n = 10 if name.startswith("search/") else 100
        x, y = data["iters"], data["times"]
        if data["sampling_mode"] != "Linear" or len(x) != n or len(y) != n:
            raise ValueError(f"unexpected samples for {name}")
        if any(not math.isfinite(a) or a <= 0 for a in x + y):
            raise ValueError("invalid iteration count or elapsed time")
        # Criterion's linear slope through the origin, ns per iteration.
        ns = math.fsum(k * t for k, t in zip(x, y)) / math.fsum(k * k for k in x)
        if not math.isclose(ns, estimate["point_estimate"], rel_tol=1e-12):
            raise ValueError(f"slope mismatch for {name}, run {batch + 1}")
        values[name][side].append(ns)
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture", type=Path, help="read 1-old/... to 8-old/... instead")
    cli.add_argument("--save", type=Path, help="write a new JSONL file with the samples")
    args = cli.parse_args()
    if args.capture:
        rows = list(extract(args.capture))
    else:
        path = Path(__file__).with_name("readings.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    results = slopes(rows)
    if args.save:
        with args.save.open("x", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
    for name, sides in results.items():
        unit, scale = ("ms", 1e6) if name.startswith("search/") else ("us", 1e3)
        print(name, unit)
        for key, samples in sides.items():
            print(f"  {key}", " ".join(f"{x / scale:.4f}" for x in samples))
        a, b = (statistics.median(sides[key]) / scale for key in ("old", "new"))
        print(f"  medians {a:.4f} -> {b:.4f}    old/new {a / b:.3f}x    change {100 * (b / a - 1):+.2f}%")


if __name__ == "__main__":
    main()
