"""Group the comparison by solver mode and check its recorded summaries.

Run with the output folder produced by compare.py --suite all. An exit status
of 3 means there are still cases with two explicit solver limits and no plan
comparison. A matching summary is not a claim that those searches succeeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import compare as witness


def read(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=witness.unique)


def check_rows(rows, suite):
    length, identity = witness.SMALL if suite == "exact" else witness.GRID
    if len(rows) != length:
        raise ValueError(f"{suite}: incomplete inventory")
    manifest = hashlib.sha256()
    for index, row in enumerate(rows):
        mode = ("Hal", "Engine")[index % 2]
        if (row["suite"], row["id"], row["mode"]) != (suite, index, mode):
            raise ValueError(f"{suite} {index}: missing or reordered row")
        if not row["key"].endswith(":" + mode):
            raise ValueError(f"{suite} {index}: wrong mode")
        manifest.update(f"{index}\t{row['key']}\n".encode())
        if row["status"] == "solver_limit":
            if row.get("error") != witness.LIMIT or "sha256" in row:
                raise ValueError(f"{suite} {index}: malformed solver limit")
        elif row["status"] not in ("ok", "infeasible") or not re.fullmatch(
            "[a-f0-9]{64}", row["sha256"]
        ):
            raise ValueError(f"{suite} {index}: invalid record")
    if manifest.hexdigest() != identity:
        raise ValueError(f"{suite}: manifest mismatch")


def group(rows):
    counts = witness.count(rows)
    if counts.get("compared", 0) + counts.get("solver_limit", 0) != len(rows):
        raise ValueError("outcome counts do not add up")
    return {k: v for k, v in counts.items() if "/" not in k}


def report(root):
    data = {}
    modes = {}
    gaps = []
    for suite in witness.STAGES:
        source = root / f"{suite}.jsonl"
        rows = [
            json.loads(line, object_pairs_hook=witness.unique)
            for line in source.read_bytes().splitlines()
        ]
        check_rows(rows, suite)
        if witness.count(rows) != read(root / f"{suite}.json"):
            raise ValueError(f"summary mismatch for {suite}")
        data[suite] = rows
        modes[suite] = {
            mode: group([r for r in rows if r["mode"] == mode])
            for mode in ("Hal", "Engine")
        }
        gaps.extend(r for r in rows if r["status"] == "solver_limit")
    if gaps != (
        read(root / "unresolved.json") if (root / "unresolved.json").exists() else []
    ):
        raise ValueError("unresolved list mismatch")
    changes = witness.effect(data["rebalanced"], data["ttft"])
    if changes != read(root / "effects.json"):
        raise ValueError("TTFT transition counts disagree")
    return {"suites": modes, "ceiling": changes, "incomplete": gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--check", type=Path, help="compare with e.g. summary.json")
    args = parser.parse_args()
    doc = report(args.results)
    if args.check and doc != read(args.check):
        raise ValueError("summary differs from the supplied file")
    print(json.dumps(doc, indent=2, sort_keys=True))
    if doc["incomplete"]:
        print(f"{len(doc['incomplete'])} cases with no plan compared.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
