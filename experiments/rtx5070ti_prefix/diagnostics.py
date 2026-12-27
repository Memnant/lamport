"""Reproduce the four secondary comparisons and tell cache lookups from actual reuse."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys

from capture import ORDER, ROOT
from replay import lines


def cell(arm, row):
    d = row["server"]
    n, p = row["count"], row["prompt"]
    details = row["cached"]
    missing = details.count(None)
    cached = sum(v for v in details if v is not None)
    # Zero-share is a negative control. Keep a missing positive report unknown.
    if missing and (row["shared"] or d["prefix_cache_hits_total"]):
        cached = None
    return dict(
        block=arm["block"],
        order=ORDER[arm["block"]],
        position=arm["position"],
        arm=arm["arm"],
        shared=row["shared"],
        count=n,
        rate=row["summary"]["output_tok_s"],
        ttft_ms=1000 * row["summary"]["ttft_s"]["p50"],
        tpot_ms=1000 * row["summary"]["tpot_s"]["mean"],
        queue_ms=1000 * d["request_queue_time_seconds_sum"] / n,
        prefill_ms=1000 * d["request_prefill_time_seconds_sum"] / n,
        preemptions=int(d["num_preemptions_total"]),
        kv_tokens=arm["profile"]["kv_tokens"],
        missing=missing,
        cached=cached,
        prompt_total=n * p,
        queries=int(d["prefix_cache_queries_total"]),
        hits=int(d["prefix_cache_hits_total"]),
        excess_queries=int(d["prefix_cache_queries_total"]) - n * p,
        excess_hits=None if cached is None else int(d["prefix_cache_hits_total"]) - cached,
    )


def diagnostics(arms):
    return [
        cell(arm, row) for arm in arms for row in sorted(arm["phases"], key=lambda p: p["shared"])
    ]


def breakdown(rows):
    measured = [r for r in rows if r["order"] != "DD"]
    for s in sorted({r["shared"] for r in measured}):
        d = {r["block"]: r for r in measured if r["shared"] == s and r["arm"] == "D"}
        p = {r["block"]: r for r in measured if r["shared"] == s and r["arm"] == "P"}
        print(f"{s} common tokens")
        for metric in ("rate", "ttft_ms", "tpot_ms", "queue_ms", "prefill_ms"):
            a, b = (statistics.median(row[metric] for row in group.values()) for group in (d, p))
            ratios = [p[i][metric] / d[i][metric] for i in d]
            print(
                f"  {metric}: D {a:.4f} P {b:.4f} paired P/D "
                f"{statistics.median(ratios):.4f} [{min(ratios):.4f},{max(ratios):.4f}]"
            )
        for name, group in [("D", d), ("P", p)]:
            print(
                name,
                "preemptions by block",
                [x["preemptions"] for x in group.values()],
                "lookup excess",
                [x["excess_queries"] for x in group.values()],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", action="store_true")
    args = cli.parse_args()
    rows = diagnostics(lines(ROOT / "observations.jsonl"))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    else:
        breakdown(rows)
