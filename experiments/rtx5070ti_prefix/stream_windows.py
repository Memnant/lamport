"""Audit the fixed 16-client prefix trials in #406 with the Python standard library.

Read only the submitted archive. The general capture tool remains permissive
about omitted counters. Here we check the stronger claims about this dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from functools import lru_cache
from pathlib import Path

DATA = "eafa47ed7ed43c94b541025d3131e17fb488ce5cd02e6672d3d5c6fa4bc84883"
ORDER = ("DP", "PD", "DD", "PD", "DP")
SQUARE = ("0132", "1203", "0132", "2310", "3021")
CLIENTS, N, PROMPT, OUT = 16, 64, 3968, 128


def check(ok, why):
    if not ok:
        raise ValueError(why)


def same(x, y):
    check(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), f"{x} != {y}")


@lru_cache(maxsize=20)
def prompt_id(seed, shared):
    """One priming input and N timed inputs, following the frozen generator."""
    draw = random.Random(seed).randrange
    prefix = [draw(1000, 30000) for _ in range(shared)]
    payload = [prefix + [draw(1000, 30000) for _ in range(PROMPT - shared)] for _ in range(N + 1)]
    check(len({tuple(x[shared : shared + 16]) for x in payload}) == N + 1, "extra block shared")
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def integrate(times):
    """Integrate outstanding and post-text streams. Tied events have zero width."""
    starts = sorted(x[0] for x in times)
    a, b = starts[CLIENTS - 1], starts[-1]
    check(a < b, "no replacement window")
    events = []
    for s, f, e, g in times:
        check(all(math.isfinite(t) for t in (s, f, e)) and 0 <= s <= f < e and g == OUT, "stream")
        events.extend(((s, 1, 0), (f, 0, 1), (e, -1, -1)))
    last = starts[0]
    active = post = 0
    wait_area = post_area = gap_area = middle = 0.0
    for t, delta, sent in sorted(events):
        dt = t - last
        if dt:
            check(0 <= post <= active <= CLIENTS, "overlap")
            wait_area += (active - post) * dt
            post_area += post * dt
            gap_area += (CLIENTS - active) * dt
            middle += post * max(0.0, min(b, t) - max(a, last))
        active += delta
        post += sent
        last = t
    check(active == post == 0, "open streams")
    duration = last - starts[0]
    # Cross-check via independent request intervals instead of event counts.
    same(wait_area, math.fsum(f - s for s, f, e, g in times))
    same(post_area, math.fsum(e - f for s, f, e, g in times))
    same(middle, math.fsum(max(0, min(b, e) - max(a, f)) for s, f, e, g in times))
    same(wait_area + post_area + gap_area, duration * CLIENTS)
    return duration, wait_area, post_area, gap_area, middle / (b - a)


def cell(launch, row, k):
    block, pos, arm = (launch[key] for key in ("block", "position", "arm"))
    shared = 992 * k
    seed = 59000 + block * 4 + k
    expected = (seed, N, PROMPT, OUT, CLIENTS, shared)
    check(
        tuple(row[x] for x in ("seed", "count", "prompt", "out", "clients", "shared")) == expected,
        "phase",
    )
    check(row["prompts_sha256"] == prompt_id(seed, shared), "input digest")
    c, t, d, s = (row[x] for x in ("cached", "times", "server", "summary"))
    check(len(c) == len(t) == N, "missing request")
    check(row["prime_cached"] is None, "unexpected prime report")
    if shared:
        check(all(type(x) is int and x == shared for x in c), "per-request cached tokens")
    else:
        check(all(x is None for x in c) and d["prefix_cache_hits_total"] == 0, "zero control")
    check(
        d["generation_tokens_total"] == N * OUT and d["prompt_tokens_total"] == N * PROMPT, "tokens"
    )
    check(d["num_preemptions_total"] >= 0, "preemptions")
    check(d["prefix_cache_queries_total"] >= d["prefix_cache_hits_total"] >= 0, "lookups")
    check(d["request_success_total"] == N and s["requests"] == N, "count")
    check(s["errors"] == s["ended_short"] == 0, "incomplete")
    span, wait, after, gap, middle = integrate(t)
    rate = N * OUT / span
    tpot = after / (N * (OUT - 1))
    same(span, s["duration_s"])
    same(rate, s["output_tok_s"])
    same(tpot, s["tpot_s"]["mean"])
    same(after / span, rate * (OUT - 1) / OUT * tpot)

    def mean(label):
        check(d[label + "_seconds_count"] == N, "server count")
        seconds = d[label + "_seconds_sum"]
        check(math.isfinite(seconds) and seconds >= 0, "server time")
        return 1000 * seconds / N

    client_ms = 1000 * wait / N
    server_ms = mean("time_to_first_token")
    kv = launch["profile"]["kv_tokens"]
    check(kv == (37776 if arm == "D" else 50144), "KV budget")
    return dict(
        block=block,
        position=pos,
        arm=arm,
        shared=shared,
        span_s=span,
        rate=rate,
        tpot_ms=1000 * tpot,
        post=after / span,
        middle_post=middle,
        wait_s=wait,
        after_s=after,
        gap_s=gap,
        client_first_ms=client_ms,
        server_first_ms=server_ms,
        server_minus_client_ms=server_ms - client_ms,
        queue_ms=mean("request_queue_time"),
        prefill_ms=mean("request_prefill_time"),
        preemptions=d["num_preemptions_total"],
        cached_reports=N - c.count(None),
        full_length_slots=min(CLIENTS if arm == "D" else 8, (kv - shared) // (4096 - shared)),
    )


def audit(rows):
    check(len(rows) == 2 * len(ORDER), "launch count")
    cells = []
    for i, launch in enumerate(rows):
        block, pos = divmod(i, 2)
        expected = (block, pos, ORDER[block][pos])
        check(tuple(launch[k] for k in ("block", "position", "arm")) == expected, "launch order")
        check(len(launch["phases"]) == 4, "phase count")
        for phase, digit in zip(launch["phases"], SQUARE[block], strict=True):
            cells.append(cell(launch, phase, int(digit)))
    return cells


def compare(cells):
    by = {(c["block"], c["position"], c["shared"]): c for c in cells}
    check(len(by) == len(cells) == 40, "duplicate or missing cell")
    for block, order in enumerate(ORDER):
        for shared in (0, 992, 1984, 2976):
            x, y = (by[block, pos, shared] for pos in (0, 1))
            # P over D regardless of launch order. For DD use second over first.
            if order != "PD":
                x, y = y, x
            ratio = x["rate"] / y["rate"]
            streams = x["post"] / y["post"]
            speed = y["tpot_ms"] / x["tpot_ms"]
            same(ratio, streams * speed)
            delta = tuple((x[f] - y[f]) / CLIENTS for f in ("wait_s", "after_s", "gap_s"))
            same(sum(delta), x["span_s"] - y["span_s"])
            yield dict(
                block=block,
                order=order,
                shared=shared,
                rate_ratio=ratio,
                stream_ratio=streams,
                per_stream_speed_ratio=speed,
                middle_ratio=x["middle_post"] / y["middle_post"],
                span_delta_s=x["span_s"] - y["span_s"],
                first_delta_s=delta[0],
                post_delta_s=delta[1],
                gap_delta_s=delta[2],
            )


def read(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == DATA, "expected the published observations.jsonl")
    return [json.loads(line) for line in raw.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, default=Path(__file__).with_name("observations.jsonl")
    )
    parser.add_argument("--csv", choices=("arms", "pairs"))
    args = parser.parse_args()
    cells = audit(read(args.file))
    pairs = list(compare(cells))
    if args.csv:
        rows = cells if args.csv == "arms" else pairs
        w = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return
    print("40 phases, 2560 timed responses. All counts and time identities verified.")
    diffs = [c["server_minus_client_ms"] for c in cells]
    print(
        f"Server minus client mean first latency positive in {sum(x > 0 for x in diffs)}/40 phases."
    )
    print("P/D except DD (second/first). Rate = streams x inverse TPOT.")
    print("block order shared      rate   streams   invTPOT    middle")
    for r in pairs:
        print(
            f"{r['block']:>5} {r['order']:>5} {r['shared']:6} {r['rate_ratio']:9.5f} "
            f"{r['stream_ratio']:9.5f} {r['per_stream_speed_ratio']:9.5f} {r['middle_ratio']:9.5f}"
        )


if __name__ == "__main__":
    main()
