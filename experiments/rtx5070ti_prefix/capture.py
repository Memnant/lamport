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
from serve_local import HOST, LABEL, gpu, require, sample, server
from serve_local import launch as effective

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


def stock(port, key, clients, prompt, out, count, seed, *, audit=None):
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
    if audit is not None:
        clean = [{k: v for k, v in r.items() if k != "error"} for r in data["records"]]
        audit.write_text(pack({"seed": seed, "before": before, "records": clean}), encoding="utf8")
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
            main = stock(
                port,
                key,
                CLIENTS,
                PROMPT,
                OUTPUT,
                COUNT,
                58000 + block,
                audit=folder / "private" / "stock.json",
            )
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
                        audit=folder / "private" / f"partial-{k}.json",
                    ),
                )
                print("Prefix complete", block, position, k, flush=True)


def check_launch(plan):
    d, de = effective(plan, "D", EAGER, AUTO_KV)
    p, pe = effective(plan, "P", EAGER, AUTO_KV)
    a = p["args"].copy()
    i = a.index("--max-num-seqs")
    require(a.pop(i + 1) == str(CLIENTS), "unexpected cap")
    a.pop(i)
    require(a == d["args"] and pe == de, "additional launch difference")
    uncal = json.loads((ROOT / "uncalibrated.vllm.json").read_text(encoding="utf8"))
    require(d["args"] == effective(uncal, "D", EAGER, AUTO_KV)[0]["args"], "training mismatch")


def ready():
    for _ in range(30):
        g = gpu()
        if g["temp_c"] < 65 and g["free_mib"] >= 8100 and g["util_pct"] < 35:
            return
        time.sleep(5)
    raise RuntimeError("GPU not idle")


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
        check_launch(plan)
        for position in (0, 1):
            if position:
                time.sleep(25)
            ready()
            dest = folder / str(position)
            dest.mkdir()
            try:
                measure_one(dest, plan, args.block, position)
            except Exception as exc:
                trace = dest / "trials.jsonl"
                if not trace.is_file() or len(trace.read_text(encoding="utf8").splitlines()) < 2:
                    raise
                (dest / "auxiliary_failure.txt").write_text(type(exc).__name__, encoding="utf8")
                print(
                    "Primary retained. Auxiliary or teardown failure",
                    type(exc).__name__,
                    flush=True,
                )
                guard = dest / "private" / "gpu.json"
                if not guard.is_file() or json.loads(guard.read_text(encoding="utf8"))["abort"]:
                    raise
    print("Capture complete", flush=True)


if __name__ == "__main__":
    main()
