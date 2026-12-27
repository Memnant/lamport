"""Recompute both the primary and overload results, without a server, network or weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

import yaml
from capture import (
    AUTO_KV,
    CLIENTS,
    COUNT,
    EAGER,
    ORDER,
    OUTPUT,
    OVERLOAD,
    PROMPT,
    ROOT,
    SECONDARY_COUNT,
    SQUARE,
    check_launch,
    training,
)
from corpus import MACHINE, build, check_stock, verify_rows
from lamport import bench, public
from prefix import CHECKS, DURATIONS, payloads
from serve_local import launch, require

TRAINING_REV = "2b49160d6d2628a94bd63e90530626569206a159"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]


def check_setup():
    samples = lines(ROOT / "training.jsonl")
    require(len(samples) == len(training()) == 12, "training size")
    require(build(samples, TRAINING_REV, "2026-12-27") == load("corpus.yaml"), "changed corpus")
    fit = load("fit.json")
    require(fit["points"] == 12 and fit["dropped_infeasible"] == 0, "incomplete fit")
    for row, (c, p, out, n, _) in zip(samples, training(), strict=True):
        metrics(row["server_including_warmup"], n + c, p, out)
    config = ROOT / "calibrations" / "public" / f"{MACHINE}.vllm.calib.yaml"
    used = public.corpus_sha256(public.load_corpus(ROOT / "corpus.yaml"))
    profile = yaml.safe_load(config.read_text(encoding="utf8"))
    require(fit["data_sha256"] == profile["data_sha256"] == used, "stale calibration inputs")
    repo = ROOT.parents[1]
    hashes = {
        "calibration": digest(config),
        "machine_sha256": digest(repo / "machines" / f"{MACHINE}.yaml"),
        "config_sha256": digest(repo / "models" / "qwen3-0.6b-base" / "config.json"),
    }
    split = load("plan.json")["split"]
    require((split["tp"], split["dp"], split["pp"]) == (1, 1, 1), "wrong placement")
    chosen = load("plan.vllm.json")
    require(bench.baseline_launch(chosen) == load("baseline.vllm.json"), "non-default comparison")
    check_launch(chosen)
    for d in [load("plan.json"), chosen]:
        require(all(d["provenance"][k] == v for k, v in hashes.items()), "stale plan input")
    require(
        chosen["provenance"]["workload"] == {"concurrency": 8, "mean_context": 4096},
        "different plan target",
    )
    return chosen


def metrics(d, n, p, out):
    require(d.keys() >= CHECKS, "missing counters")
    require(all(math.isfinite(x) and x >= 0 for x in d.values()), "counter reset")
    require(
        d["request_success_total"] == n and all(d[k + "_count"] == n for k in DURATIONS),
        "missing histogram observations",
    )
    require(
        d["prompt_tokens_total"] == n * p and d["generation_tokens_total"] == n * out,
        "token totals",
    )
    require(d["prefix_cache_hits_total"] <= d["prefix_cache_queries_total"], "impossible lookups")


def restore(times):
    return [
        dict(
            start_s=s,
            first_s=f,
            end_s=e,
            generated=g,
            prompt_tokens=PROMPT,
            output_tokens=OUTPUT,
            error=None,
        )
        for s, f, e, g in times
    ]


def check_phase(row, block, k):
    expected = (59000 + 4 * block + k, SECONDARY_COUNT, PROMPT, k * 992)
    require(tuple(row[x] for x in ("seed", "count", "prompt", "shared")) == expected, "wrong cell")
    require((row["clients"], row["out"]) == (OVERLOAD, OUTPUT), "wrong load")
    _, sha = payloads(*expected)
    require(row["prompts_sha256"] == sha, "prompt mismatch")
    summary = verify_rows(restore(row["times"]), SECONDARY_COUNT, PROMPT, OUTPUT)
    require(row["summary"] == summary, "changed phase timings")
    d = row["server"]
    metrics(d, SECONDARY_COUNT, PROMPT, OUTPUT)
    c = row["cached"]
    require(len(c) == SECONDARY_COUNT, "missing per-request cache data")
    require(
        all(x is None or (type(x) is int and 0 <= x <= PROMPT and x % 16 == 0) for x in c),
        "invalid block hit count",
    )
    if row["shared"]:
        require(any(x is not None for x in c), "no positive cache control")
    else:
        require(not any(c) and d["prefix_cache_hits_total"] == 0, "unintended cache hit")
    return summary["output_tok_s"]


def check_arm(row, plan, block, pos):
    label = ORDER[block][pos]
    require(
        (row["block"], row["position"], row["arm"]) == (block, pos, label), "arm or order mismatch"
    )
    conf, _ = launch(plan, label, EAGER, AUTO_KV)
    require(row["args"] == conf["args"], "wrong effective launch")
    engine = row["profile"]
    require(
        engine["version"] == "0.11.2"
        and engine["backend"] == "FLASH_ATTN"
        and engine["dtype"] == "bfloat16"
        and engine["kv_dtype"] == "auto"
        and engine["prefix"]
        and engine["kv_tokens"] > 0,
        "different engine",
    )
    require(
        bool(row["gpu"]) and all(t < 84 and free >= 1024 for t, _, free, _, _ in row["gpu"]),
        "incomplete telemetry or aborted run",
    )
    stock = row["stock"]
    primary = {**stock["client"], "records": restore(stock["times"])}
    check_stock({**stock, "client": primary}, CLIENTS, PROMPT, OUTPUT, COUNT, 58000 + block)
    metrics(stock["server_including_warmup"], COUNT + CLIENTS, PROMPT, OUTPUT)
    primary["launch"] = {k: conf[k] for k in ["args", "env", "replicas"]}
    rates = {k: check_phase(v, block, k) for v, k in zip(row["phases"], SQUARE[block], strict=True)}
    return primary, rates


def pair(rows, plan, block):
    # The denominator is always D. In DD the second default is the numerator.
    a, b = [check_arm(row, plan, block, i) for i, row in enumerate(rows)]
    if ORDER[block] == "PD":
        a, b = b, a
    result = {"baseline": a[0], "plan": b[0], "comparison": bench.compare(a[0], b[0])}
    require(not result["comparison"]["warnings"], "invalid primary comparison")
    return result, [b[1][k] / a[1][k] for k in range(4)]


def verify(rows, plan):
    require(len(rows) == 2 * len(ORDER), "expected all launches")
    main, counts, values, diffs = None, [], [], []
    for block, order in enumerate(ORDER):
        result, r = pair(rows[2 * block : 2 * block + 2], plan, block)
        if block == 0:
            main = result
        m = result["comparison"]["metrics"]["output_tok_s"]
        diff = r[-1] - r[0]
        print(
            f"{block} {order}: {m['ratio']:.4f} ({m['ci95'][0]:.3f} to {m['ci95'][1]:.3f})",
            "diagnostics",
            " ".join(f"{x:.4f}" for x in r),
            f"delta {diff:+.4f}",
        )
        if order != "DD":
            counts.append(m["ratio"])
            values.append(r)
            diffs.append(diff)
    print("Primary P/D range", min(counts), max(counts))
    print("Median diagnostic ratios", [stats.median(xs) for xs in zip(*values, strict=True)])
    print("Median within-pair change", stats.median(diffs))
    return main


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write-primary", type=Path, help="create a new scorer input")
    args = cli.parse_args()
    ab = verify(lines(ROOT / "observations.jsonl"), check_setup())
    if args.write_primary:
        with args.write_primary.open("x", encoding="utf8") as out:
            print(json.dumps(ab, sort_keys=True, indent=2, allow_nan=False), file=out)
    else:
        require(ab == load("ab.json"), "primary result differs")
        print("Primary scorer input reproduced from client timestamps.")
