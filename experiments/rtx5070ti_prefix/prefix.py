"""A token-controlled secondary diagnostic. The primary workload uses bench.measure."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from lamport import bench
from serve_local import HOST, LABEL, require, sample


def payloads(seed, n, prompt, shared):
    require(0 <= shared <= prompt - 16 and shared % 16 == 0, "block alignment")
    rng = random.Random(seed)
    prefix = [rng.randrange(*bench.TOKEN_IDS) for _ in range(shared)]
    rows = [
        prefix + [rng.randrange(*bench.TOKEN_IDS) for _ in range(prompt - shared)]
        for _ in range(n + 1)
    ]  # row zero is the priming request
    suffixes = {tuple(row[shared : shared + 16]) for row in rows}
    require(len(suffixes) == n + 1, "unexpected complete block after prefix")
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return rows, digest


def request(port, key, prompt, out, t0):
    body = json.dumps(
        {
            "model": LABEL,
            "prompt": prompt,
            "max_tokens": out,
            "min_tokens": out,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {key}",
    }
    conn = http.client.HTTPConnection(HOST, port, timeout=180)
    record = bench.Record(len(prompt), out, time.perf_counter() - t0)
    usage, done = None, False
    try:
        conn.request("POST", "/v1/completions", body, headers)
        resp = conn.getresponse()
        require(resp.status == 200, f"completion failed with HTTP {resp.status}")
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices and choices[0].get("text") and record.first_s is None:
                record.first_s = time.perf_counter() - t0
        record.end_s = time.perf_counter() - t0
        require(done and usage and record.first_s is not None, "incomplete stream")
        require(usage["prompt_tokens"] == len(prompt), "wrong prompt size")
        require(usage["completion_tokens"] == out, "wrong generation length")
        record.generated = int(usage["completion_tokens"])
        detail = usage.get("prompt_tokens_details") or {}
        cached = detail.get("cached_tokens")
        require(
            cached is None or (type(cached) is int and 0 <= cached <= len(prompt)),
            "invalid cached token count",
        )
        return record, cached
    finally:
        conn.close()


CHECKS = {
    "request_success_total",
    "prompt_tokens_total",
    "generation_tokens_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "num_preemptions_total",
}
DURATIONS = (
    "time_to_first_token_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
)
CHECKS.update(k + suffix for k in DURATIONS for suffix in ("_sum", "_count"))


def counters(port, before, expected, *, wait=15):
    """Read two stable snapshots, including histogram counts, after the clients drain."""
    require(before.keys() >= CHECKS, "missing initial counter")
    previous = None
    end = time.monotonic() + wait
    while True:
        now = sample(port)
        require(now.keys() >= CHECKS, "missing final counter")
        change = {k: now[k] - before[k] for k in sorted(CHECKS)}
        require(all(math.isfinite(v) and v >= 0 for v in change.values()), "counter reset")
        n = change.get("request_success_total", 0)
        if (
            n == expected
            and change == previous
            and all(change[k + "_count"] == n for k in DURATIONS)
        ):
            return now, change
        previous = change
        require(n <= expected, "unexpected additional requests")
        require(time.monotonic() < end, f"only {n} requests accounted for")
        time.sleep(0.2)


def phase(port, key, *, seed, clients, count, prompt, out, shared, audit=None):
    """Prime, drain, then use independent closed-loop clients. No warm-ups in the deltas."""
    prompts, sha = payloads(seed, count, prompt, shared)
    before = sample(port)
    _, prime_cache = request(port, key, prompts[0], 4, time.perf_counter())
    before, prime = counters(port, before, 1)
    require(prime["generation_tokens_total"] == 4, "wrong prime count")
    records = [None] * count
    indices = iter(range(count))
    lock = threading.Lock()
    start = time.perf_counter()

    def client():
        while True:
            with lock:
                i = next(indices, None)
            if i is None:
                return
            records[i] = request(port, key, prompts[i + 1], out, start)

    try:
        with ThreadPoolExecutor(max_workers=clients) as pool:
            futures = [pool.submit(client) for _ in range(clients)]
            for f in futures:
                f.result()
        _, delta = counters(port, before, count)
        rows, cached = zip(*records, strict=True)
        require(delta.get("generation_tokens_total") == count * out, "completion count mismatch")
    except Exception as exc:
        if audit is not None:
            partial = [None if r is None else [asdict(r[0]), r[1]] for r in records]
            audit.write_text(
                json.dumps(
                    {"seed": seed, "before": before, "error": type(exc).__name__, "slots": partial}
                ),
                encoding="utf8",
            )
        raise
    return {
        "seed": seed,
        "clients": clients,
        "shared": shared,
        "prompt": prompt,
        "out": out,
        "prompts_sha256": sha,
        "prime_cached": prime_cache,
        "count": count,
        "server": delta,
        "cached": cached,
        "summary": bench.summarise(rows),
        "records": [asdict(r) for r in rows],
    }
