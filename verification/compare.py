#!/usr/bin/env python3
"""Compare two builds of equivalence.rs. Only the supplied witnesses are run."""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# SHA-256 of the frozen sequence of UTF-8 "id<TAB>key<LF>" records.
MANIFEST = {
    "bench": (6, "9f7d357accfac79be052a043ca4efb7494782a35729ca67d481c7037cf21d955"),
    "all": (2960, "c0d7260b73f115818037a9a877b48eaa407bd62b4859ae66c378ea7b6aeb9028"),
}
PLACEMENT = {"plan", "step", "ir", "objective_s", "tpot_bits", "layer_group_by_index", "launch"}
STDBUF = shutil.which("stdbuf") if sys.platform.startswith("linux") else None
PREFIX = [STDBUF, "-o0"] if STDBUF else []


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def invalid_number(token):
    raise ValueError(f"unexpected JSON float/constant {token!r}")


def read(exe, args, noise, side):
    proc = subprocess.run([*PREFIX, exe, *args], capture_output=True, check=False)
    rows = []
    for raw in io.BytesIO(proc.stdout):
        try:
            row = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_number,
                             parse_float=invalid_number)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # HiGHS may print separate text lines. Never try to repair an interleaved record.
            if raw.lstrip().startswith(b"{") or b'{"' in raw:
                raise ValueError("damaged JSON line") from exc
            noise[side] += 1
            continue
        if not isinstance(row, dict) or not raw.endswith(b"\n"):
            raise ValueError("expected LF-terminated JSON object")
        if "error" in row or "errors" in row:
            raise ValueError(f"witness error ({row.get('status')})")
        rows.append((row, raw))
    if proc.returncode:
        raise ValueError(f"witness exit {proc.returncode}")
    return rows


def manifest(exe, suite, noise, side):
    rows = read(exe, ["--suite", suite, "--list"], noise, side)
    size, expected = MANIFEST[suite]
    if len(rows) != size:
        raise ValueError(f"--list returned {len(rows)} rows, expected {size}")
    keys = []
    digest = hashlib.sha256()
    for i, (row, _) in enumerate(rows):
        key = row.get("key")
        if type(row.get("id")) is not int or row["id"] != i or not isinstance(key, str) or not key:
            raise ValueError(f"invalid --list entry at id={i}")
        keys.append(key)
        digest.update(f"{i}\t{key}\n".encode())
    if len(set(keys)) != size or digest.hexdigest() != expected:
        raise ValueError("wrong or duplicate keys in frozen manifest")
    return keys


def check(row, i, key):
    if type(row.get("id")) is not int or row["id"] != i or row.get("key") != key:
        raise ValueError("wrong id/key")
    status = row.get("status")
    if status not in ("ok", "infeasible") or not isinstance(row.get("input"), dict):
        raise ValueError(f"invalid result, status={status!r}")
    stats, ties, best = row["stats"], row["ties"], row["best"]
    if not isinstance(stats, dict) or not isinstance(ties, list):
        raise ValueError("missing stats or ties")
    for field in ("candidates", "placed", "pruned", "ties"):
        if type(stats.get(field)) is not int or stats[field] < 0:
            raise ValueError(f"invalid counter {field}")
    if stats["ties"] != len(ties):
        raise ValueError("inconsistent tie count")
    if status == "infeasible":
        if best is not None or ties:
            raise ValueError("infeasible result includes placements")
    else:
        for plan in [best, *ties]:
            if not isinstance(plan, dict) or not PLACEMENT <= plan.keys():
                raise ValueError("missing placement payload")
            if plan["step"]["feasible"] is not True or set(plan["launch"]) != {"vllm", "sglang"}:
                raise ValueError("infeasible plan or missing launch description")
            if plan["step"]["tpot"] != "f64:" + plan["tpot_bits"]:
                raise ValueError("inconsistent TPOT bits")
    return status


def compare(exes, item):
    i, key = item
    noise, lines, statuses, errors = [0, 0], [], [], []
    for side, exe in enumerate(exes):  # sequential for this id, even under --jobs
        try:
            rows = read(exe, ["--id", str(i)], noise, side)
            if len(rows) != 1:
                raise ValueError(f"expected 1 JSON record, got {len(rows)}")
            row, raw = rows[0]
            statuses.append(check(row, i, key))
            lines.append(raw)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{('before', 'after')[side]}: {exc}")
    if not errors and lines[0] != lines[1]:
        pair = " vs ".join(hashlib.sha256(line).hexdigest() for line in lines)
        errors.append(f"byte mismatch ({'/'.join(statuses)}), SHA-256 {pair}")
    if errors:
        return i, noise, "failed", None, "; ".join(errors)
    return i, noise, statuses[0], hashlib.sha256(lines[0]).digest(), ""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--suite", choices=MANIFEST, default="bench")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    exes = (args.before.resolve(), args.after.resolve())
    noise = [0, 0]
    try:
        if os.path.samefile(*exes):
            cli.error("supply two distinct builds")
        keys = manifest(exes[0], args.suite, noise, 0)
        if manifest(exes[1], args.suite, noise, 1) != keys:
            raise ValueError("different manifests")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))

    print(f"suite={args.suite} cases={len(keys)} jobs={args.jobs} stdbuf={bool(PREFIX)}", flush=True)
    totals, failed, digest = Counter(), [], hashlib.sha256()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        # map yields in id order. Keep only the digest of each already compared line.
        for i, extra, outcome, block, message in pool.map(lambda x: compare(exes, x), enumerate(keys)):
            totals[outcome] += 1
            noise[0] += extra[0]
            noise[1] += extra[1]
            if block is None:
                failed.append(i)
                print(f"FAIL id={i} {keys[i]} {message}", file=sys.stderr, flush=True)
            else:
                digest.update(block)
            if i < 6 or (i + 1) % 100 == 0 or i + 1 == len(keys):
                print(f"checked={i+1}/{len(keys)} failed={len(failed)}", flush=True)

    print(f"ok={totals['ok']} infeasible={totals['infeasible']} failed={len(failed)}")
    print(f"extra_stdout_lines before={noise[0]} after={noise[1]}")
    if failed:
        print("failed_ids=" + ",".join(map(str, failed)))
        return 1
    print(f"aggregate_sha256={digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
