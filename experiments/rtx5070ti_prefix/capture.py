"""Acquire independent calibration runs or one pre-registered block. Linux, one local GPU."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from lamport import bench
from prefix import counters, phase
from serve_local import HOST, LABEL, require, sample, server

ROOT = Path(__file__).resolve().parent
ORDER = ("DP", "PD", "DD", "PD", "DP")
SQUARE = ((0, 1, 3, 2), (1, 2, 0, 3), (0, 1, 3, 2), (2, 3, 1, 0), (3, 0, 2, 1))
PROMPT, OUTPUT = 3968, 128
CLIENTS, COUNT = 8, 80
OVERLOAD, SECONDARY_COUNT = 16, 64
EAGER, AUTO_KV = False, True


def training():
    cells = [(n, p) for n in (1, 2, 4, 6) for p in (320, 832, 1600)]
    random.Random(5070).shuffle(cells)
    return [(n, p, 64, max(24, 6 * n), 31200 + i) for i, (n, p) in enumerate(cells)]


def pack(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def record(fp, value):
    print(pack(value), file=fp, flush=True)


def stock(port, key, clients, prompt, out, count, seed):
    requests, _ = bench.requests_from(
        clients + count, seed, prompt_tokens=prompt, output_tokens=out, max_model_len=4096
    )
    before = sample(port)
    data = bench.measure(
        [f"http://{HOST}:{port}"],
        LABEL,
        requests,
        clients,
        seed=seed,
        warmup=clients,
        timeout=180,
        api_key=key,
    )
    _, metrics = counters(port, before, count + clients)
    # Do not publish the ephemeral port. All timings and token counts are original.
    data["urls"] = ["http://127.0.0.1"]
    require(len(data["records"]) == count, "missing responses")
    require(
        all(r["error"] is None and r["generated"] == out for r in data["records"]),
        "failed or shortened response",
    )
    require(math.isfinite(data["summary"]["output_tok_s"]), "invalid throughput")
    require(
        metrics.get("generation_tokens_total") == (clients + count) * out,
        "server completion count disagrees with the workload",
    )
    return {"client": data, "server_including_warmup": metrics}


def measure_one(folder, plan, block, position):
    arm = ORDER[block][position]
    with server(folder, plan, arm, folder / "private", eager=EAGER, auto_kv=AUTO_KV) as info:
        port, key, ready, launch = info
        with (folder / "trials.jsonl").open("x", encoding="utf8") as fp:
            record(
                fp,
                {
                    "block": block,
                    "position": position,
                    "arm": arm,
                    "ready_s": ready,
                    "args": launch["args"],
                },
            )
            main = stock(port, key, CLIENTS, PROMPT, OUTPUT, COUNT, 58000 + block)
            record(fp, main)
            print("Stock complete", block, position, flush=True)
            for k in SQUARE[block]:
                record(
                    fp,
                    phase(
                        port,
                        key,
                        clients=OVERLOAD,
                        count=SECONDARY_COUNT,
                        prompt=PROMPT,
                        out=OUTPUT,
                        shared=k * (PROMPT // 4),
                        seed=59000 + block * 4 + k,
                    ),
                )
                print("Prefix complete", block, position, k, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("training", "block"))
    parser.add_argument("dest", type=Path, help="a new local directory for this run")
    parser.add_argument("--block", type=int, choices=range(len(ORDER)))
    args = parser.parse_args()
    folder = args.dest.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    if args.action == "training":
        plan = json.loads((ROOT / "uncalibrated.vllm.json").read_text(encoding="utf8"))
        with server(folder, plan, "D", folder / "private", eager=EAGER, auto_kv=AUTO_KV) as info:
            port, key, _, _ = info
            with (folder / "training.jsonl").open("x", encoding="utf8") as f:
                for cell in training():
                    record(f, stock(port, key, *cell))
                    print("Recorded", cell, flush=True)
    else:
        require(args.block is not None, "select a block")
        plan = json.loads((ROOT / "plan.vllm.json").read_text(encoding="utf8"))
        for position in (0, 1):
            if position:
                time.sleep(25)
            dest = folder / str(position)
            dest.mkdir()
            measure_one(dest, plan, args.block, position)
    print("Capture complete", flush=True)


if __name__ == "__main__":
    main()
