#!/usr/bin/env python3
"""Compare two offline Lamport search witnesses for the exact same frozen cases."""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# SHA-256 over "id<TAB>key<LF>" in emission order. Each input has both modes.
GRID = (3364, "679715a555521116d2cf3c864c48939eefc7295fa58bd004618c54885381b215")
SMALL = (50, "d9db46a5202aa4274879a64c5c85399e137b0ce6f1dc538f5fcc09aee0e37b54")
STAGES = {"rebalanced": "Rebalanced", "even": "Even", "exact": "Exact", "ttft": "Rebalanced"}
LIMITS = ((128, 0.005), (512, 0.05), (2048, 1.0), (8192, 4.0))
PAYLOAD = {"plan", "step", "ir", "objective_s", "tpot_bits", "layer_group_by_index", "launch"}
STDBUF = shutil.which("stdbuf") if sys.platform.startswith("linux") else None
PREFIX = [STDBUF, "-o0"] if STDBUF else []


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(kvs):
    obj = dict(kvs)
    require(len(obj) == len(kvs), "duplicate JSON key")
    return obj


def no_float(s):
    raise ValueError(f"unexpected JSON float/constant {s!r}")


def bits(s):
    require(isinstance(s, str) and len(s) == 20 and s.startswith("f64:"), "malformed bits")
    value = struct.unpack(">d", bytes.fromhex(s[4:]))[0]
    require(math.isfinite(value), "non-finite float")
    return value


def digest(obj):
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


LIMIT = 'search_within: Solver("placement solver failed: ReachedSolutionLimit")'


class LimitReached(Exception):
    """Recognise exactly the explicit nonzero exit of the public API witness."""


def read(exe, suite, args, timeout):
    proc = subprocess.run(
        [*PREFIX, exe, *args],
        env={**os.environ, "LAMPORT_WITNESS": suite},
        capture_output=True, check=False, timeout=timeout,
    )
    if proc.returncode == 1 and len(args) == 2 and args[0] == "--id":
        line = proc.stdout
        if line.count(b"\n") == 1 and line.endswith(b"\n"):
            item = json.loads(line, object_pairs_hook=unique, parse_float=no_float, parse_constant=no_float)
            if isinstance(item, dict) and item.get("status") == "error" and item.get("error") == LIMIT:
                raise LimitReached(item, line)
    if proc.returncode:
        raise ValueError(f"witness exit {proc.returncode}: {proc.stderr[-180:]!r} "
                         f"stdout tail {proc.stdout[-520:]!r}")
    result = []
    for line in io.BytesIO(proc.stdout):
        # stdbuf avoids native messages landing inside records. Extra lines are failures.
        obj = json.loads(line, object_pairs_hook=unique, parse_float=no_float, parse_constant=no_float)
        require(isinstance(obj, dict) and line.endswith(b"\n"), "expected LF-terminated JSON")
        require("error" not in obj and "errors" not in obj, "witness error")
        result.append((obj, line))
    return result


def manifest(exe, suite, timeout):
    raw = read(exe, suite, ["--list"], timeout)
    size, expected = SMALL if suite == "exact" else GRID
    require(len(raw) == size, f"expected {size} cases")
    seq = []
    h = hashlib.sha256()
    for i, (r, _) in enumerate(raw):
        require(r["variant"] == suite and type(r["id"]) is int and r["id"] == i, "wrong inventory")
        require(r["mode"] == ("Hal", "Engine")[i % 2], "missing paired modes")
        require(r["key"] == ":".join(r[k] for k in ("suite", "scenario", "model", "machine", "mode")),
                "inconsistent case key")
        seq.append(r)
        h.update(f"{i}\t{r['key']}\n".encode())
    require(len({r["key"] for r in seq}) == size and h.hexdigest() == expected,
            "wrong or duplicate case in manifest")
    return seq


def check_case(row, header, suite):
    for k, v in header.items():
        require(type(row[k]) is type(v) and row[k] == v, "wrong row or metadata")
    idx, mode = row["id"], row["mode"]
    inp = row["input"]
    require(row["variant"] == suite and inp["stages"] == STAGES[suite], "wrong stages")
    expected_bench = suite == "rebalanced" and row["suite"] == "bench" and mode == "Hal"
    require(row["upstream_bench"] is expected_bench, "incorrect benchmark flag")
    if suite == "exact":
        middle = row["scenario"] == "middle-stages"
        require(inp["max_pp"] == (4 if middle else 2) and inp["prune"] is False, "wrong exact bounds")
        if middle:
            require(inp["allow_dp"] is False and inp["groups"] == [4] and bits(inp["tie_band"]) == 1000,
                    "missing middle-stage stress settings")
    prompt, target = LIMITS[(idx // 2) % len(LIMITS)]
    if suite == "ttft":
        length, images, ceiling = inp["ttft"]
        require(length == prompt and bits(images) == 0 and bits(ceiling) == target, "wrong TTFT inputs")
    else:
        require(inp["ttft"] is None, "unexpected ceiling")
    status, stats, best, ties = row["status"], row["stats"], row["best"], row["ties"]
    require(status in ("ok", "infeasible") and isinstance(ties, list), "unexpected result")
    for field in ("candidates", "placed", "pruned", "ties"):
        require(type(stats[field]) is int and stats[field] >= 0, "invalid search counter")
    require(len(ties) == stats["ties"], "incorrect tie count")
    if status == "infeasible":
        require(best is None and not ties, "infeasible case has plans")
    else:
        require(best is not None, "missing winner")
    require(not expected_bench or best is not None, "missing upstream benchmark winner")
    plans = [] if best is None else [best, *ties]
    times = []
    for p in plans:
        require(PAYLOAD <= p.keys(), "missing plan payload")
        require(p["step"]["feasible"] is True and set(p["launch"]) == {"vllm", "sglang"},
                "infeasible plan or missing launch description")
        require(p["step"]["tpot"] == "f64:" + p["tpot_bits"], "TPOT bits disagree")
        times.append(bits(p["step"]["tpot"]))
        pp, parts = p["plan"]["pp"], p["plan"]["stage_layers"]
        require(type(pp) is int and pp >= 1, "invalid stage count")
        if parts is not None:
            require(isinstance(parts, list) and len(parts) == pp
                    and all(type(v) is int and v > 0 for v in parts)
                    and sum(parts) == len(p["layer_group_by_index"]), "invalid explicit partition")
    if times:
        require(0 < times[0] and times == sorted(times), "unordered or nonpositive TPOT")
        require(times[-1] <= times[0] * (1 + bits(inp["tie_band"])), "tie outside band")
    pps = {p["plan"]["pp"] for p in plans}
    if suite == "exact" and row["scenario"] == "middle-stages":
        require(4 in pps, "missing four-stage output")
    observations = row.get("observed_ttft_s", [])
    expected = len(plans) if suite == "ttft" else int(suite == "rebalanced" and best is not None)
    require(len(observations) == expected, "wrong observed TTFT count")
    for t in observations:
        value = bits(t)
        require(value >= 0 and (suite != "ttft" or value <= target), "TTFT over ceiling")
    return {
        "id": idx, "key": row["key"], "mode": mode, "suite": suite, "status": status,
        "inputs": digest({k: v for k, v in inp.items() if k != "ttft"}),
        "winner": None if not best else digest(best["plan"]),
        "winner_tpot": None if not best else best["step"]["tpot"],
        "winner_ttft": observations[0] if observations else None,
        "ties": digest([(v["plan"], v["step"]["tpot"]) for v in ties]),
        "timed_plans": len(observations), "multi": any(n > 1 for n in pps),
        "ties_returned": len(ties), "several_ties": len(ties) > 1,
        "four": 4 in pps, "partition": any(p["plan"]["stage_layers"] for p in plans),
    }


def compare(exes, header, suite, timeout):
    raw = []
    metrics = None
    errors, limits = [], []
    for label, exe in zip(("before", "after"), exes, strict=True):
        try:
            parts = read(exe, suite, ["--id", str(header["id"])], timeout)
            require(len(parts) == 1, f"expected one row, got {len(parts)}")
            row, line = parts[0]
            if not raw:
                metrics = check_case(row, header, suite)
            else:
                check_case(row, header, suite)
            raw.append(line)
        except LimitReached as failure:
            item, line = failure.args
            if (digest(item) != digest({**header, "status": "error", "error": LIMIT})
                    or header["upstream_bench"]):
                errors.append(f"{label} unexpected limit report")
            limits.append(line)
        except (OSError, subprocess.SubprocessError, TypeError, ValueError, KeyError, IndexError) as err:
            errors.append(f"{label} {err}")
    if errors:
        # Even two identical failures provide no evidence of plan equality.
        return None, " | ".join(errors)
    if limits:
        if len(limits) != 2 or limits[0] != limits[1]:
            return None, "unilateral or different solver limit"
        # Keep the slot for cross-suite alignment. Never credit a solver error
        # as a match, even if the two error reports are identical.
        return {"id": header["id"], "key": header["key"], "mode": header["mode"],
                "suite": suite, "status": "solver_limit", "error": LIMIT}, None
    digests = [hashlib.sha256(x).hexdigest() for x in raw]
    if raw[0] != raw[1]:
        return None, "byte mismatch " + " vs ".join(digests)
    metrics["sha256"] = digests[0]
    return metrics, None


def count(rows):
    totals = Counter()
    aggregate = hashlib.sha256()
    for info in rows:
        totals[info["status"]] += 1
        totals[info["mode"] + "/" + info["status"]] += 1
        if info["status"] == "solver_limit":
            continue
        totals["compared"] += 1
        for k in ("multi", "four", "partition", "timed_plans", "ties_returned", "several_ties"):
            totals[k] += int(info[k])
        aggregate.update(bytes.fromhex(info["sha256"]))
    return {"size": len(rows), "digest": aggregate.hexdigest(), **dict(sorted(totals.items()))}


def effect(free, capped):
    require(len(free) == len(capped) == GRID[0], "TTFT comparison needs both full inventories")
    totals = Counter()
    for i, (a, b) in enumerate(zip(free, capped)):
        require(a["id"] == i == b["id"] and a["key"] == b["key"], "TTFT pairing mismatch")
        require(a["suite"] == "rebalanced" and b["suite"] == "ttft", "wrong paired modes")
        if "solver_limit" in (a["status"], b["status"]):
            totals["incomplete_pairs"] += 1
            continue
        require(a["inputs"] == b["inputs"], "input other than TTFT differs")
        target = LIMITS[(i // 2) % len(LIMITS)][1]
        if a["status"] == "infeasible":
            name = "already_infeasible" if b["status"] == "infeasible" else "newly_feasible"
        else:
            if bits(a["winner_ttft"]) > target:
                totals["unlimited_winner_exceeds_cap"] += 1
            if b["status"] == "infeasible":
                name = "newly_infeasible"
                if bits(a["winner_ttft"]) <= target:
                    totals["within_cap_but_now_infeasible"] += 1
            elif a["winner"] != b["winner"]:
                name = "changed_winner"
            elif a["winner_tpot"] != b["winner_tpot"]:
                name = "same_plan_different_tpot"
            elif a["ties"] != b["ties"]:
                name = "ties_only"
            else:
                name = "same_choice"
        totals[name] += 1
    require(not totals["newly_feasible"], "TTFT ceiling made an infeasible case feasible")
    require(not totals["within_cap_but_now_infeasible"], "lost a feasible in-limit plan")
    require(not totals["same_plan_different_tpot"], "TTFT ceiling changed TPOT of the same plan")
    require(totals["unlimited_winner_exceeds_cap"] > 0, "ceiling never excluded a winner")
    return dict(sorted(totals.items()))


def run(exes, suite, args):
    headers = [manifest(p, suite, args.timeout) for p in exes]
    require(headers[0] == headers[1], "different manifests")
    selected = headers[0]
    if args.ids is not None:
        ids = [int(item) for item in args.ids.split(",")]
        require(ids and len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < len(selected),
                "invalid id selection")
        selected = [selected[i] for i in sorted(ids)]
    print(f"{suite}: {len(selected)} pairs, jobs={args.jobs}, stdbuf={bool(PREFIX)}", flush=True)
    rows, failures = [], []
    limits = 0
    name = suite if args.ids is None else f"{suite}-subset"
    with (args.out / f"{name}.jsonl").open("x", encoding="utf8", newline="\n") as f:
        def work(h):
            return compare(exes, h, suite, args.timeout)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for n, (header, (metrics, message)) in enumerate(zip(selected, pool.map(work, selected)), 1):
                if message:
                    failures.append(header["id"])
                    print(f"FAIL {header['id']} {header['key']} {message}", file=sys.stderr, flush=True)
                else:
                    rows.append(metrics)
                    if metrics["status"] == "solver_limit":
                        limits += 1
                        print(f'NO PLAN COMPARED {suite} {header["id"]} {header["key"]}: {LIMIT} on both',
                              file=sys.stderr, flush=True)
                    print(json.dumps(metrics, sort_keys=True), file=f, flush=True)
                if n in {1, len(selected)} or n % 50 == 0:
                    print(f"{suite} {n}/{len(selected)} failed={len(failures)} limits={limits}", flush=True)
    require(not failures and len(rows) == len(selected), f"incomplete comparison, failures {failures}")
    totals = count(rows)
    if args.ids is None:
        require(totals.get("Hal/ok") and totals.get("Engine/ok"), "no winner in one mode")
        if suite == "exact":
            require(totals["partition"] and totals["four"] >= 2, "incomplete Exact coverage")
        if suite == "rebalanced":
            require(totals["several_ties"], "no case returned multiple ties")
    print(json.dumps({name: totals}, sort_keys=True), flush=True)
    (args.out / f"{name}.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--suite", choices=["all", *STAGES], required=True)
    parser.add_argument("--ids", help="comma-separated case ids for a partial smoke test")
    parser.add_argument("--out", type=Path, required=True, help="directory for new output files")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600, help="per witness process, in seconds")
    args = parser.parse_args()
    exes = args.before.resolve(strict=True), args.after.resolve(strict=True)
    if os.path.samefile(*exes) or args.jobs < 1 or args.timeout < 1:
        parser.error("use two different builds and positive job/timeout limits")
    if exes[0].read_bytes() == exes[1].read_bytes():
        parser.error("witness executable contents are identical, check both builds")
    if args.suite == "all" and args.ids:
        parser.error("select a single suite with --ids")
    args.out.mkdir(exist_ok=True, parents=True)
    suites = list(STAGES) if args.suite == "all" else [args.suite]
    if any(args.out.iterdir()):
        parser.error("select a new or empty output directory")
    data = {s: run(exes, s, args) for s in suites}
    if args.suite == "all":
        results = effect(data["rebalanced"], data["ttft"])
        print("Effect of the ceiling", json.dumps(results, sort_keys=True), flush=True)
        (args.out / "effects.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


    unresolved = [r for suite in data.values() for r in suite if r["status"] == "solver_limit"]
    if unresolved:
        (args.out / "unresolved.json").write_text(json.dumps(unresolved, indent=2) + "\n", encoding="utf8")
        print(f"Incomplete: {len(unresolved)} paired solver limits. See unresolved.json.", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
