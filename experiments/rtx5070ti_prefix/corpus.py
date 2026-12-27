"""Turn an audited independent training log into public calibrate input."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from capture import training
from lamport import bench
from serve_local import LABEL, require

MACHINE = "rtx5070ti-laptop-1"
MODEL = "qwen3-0.6b-base"


def verify_rows(rows, n, p, out):
    require(len(rows) == n, "missing requests")
    valid = []
    for fields in rows:
        r = bench.Record(**fields)
        require(r.ok and r.generated == out == r.output_tokens, "incomplete generation")
        require(p == r.prompt_tokens, "wrong prompt length")
        require(0 <= r.start_s <= r.first_s < r.end_s and math.isfinite(r.end_s), "bad timing")
        valid.append(r)
    return bench.summarise(valid)


def check_stock(run, clients, prompt, out, count, seed):
    r = run["client"]
    require(r["schema"] == "bench-result-v1" and r["model"] == LABEL, "wrong server")
    require((r["concurrency"], r["warmup"], r["seed"]) == (clients, clients, seed), "wrong input")
    summary = verify_rows(r["records"], count, prompt, out)
    require(summary == r["summary"], "stale summary")
    server = run["server_including_warmup"]
    require(server["request_success_total"] == count + clients, "missing completions")
    require(server["generation_tokens_total"] == out * (count + clients), "wrong output count")
    return summary["tpot_s"]["mean"]


def build(data, commit, date):
    require(re.fullmatch("[0-9a-f]{40}", commit), "expected full training revision")
    require(re.fullmatch(r"\d{4}-\d\d-\d\d", date), "expected UTC date")
    url = f"https://github.com/Memnant/lamport/blob/{commit}/experiments/rtx5070ti_prefix/training.jsonl"
    points = []
    for i, (row, cell) in enumerate(zip(data, training(), strict=True), 1):
        c, p, out, _, seed = cell
        points.append(
            {
                "id": f"laptop-5070ti-{seed}",
                "source": {
                    "kind": "open-benchmark",
                    "date": date,
                    "evidence": "raw-file",
                    "url": f"{url}#L{i}",
                },
                "engine": "vllm",
                "engine_version": "0.11.2",
                "model": MODEL,
                "machine": MACHINE,
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": check_stock(row, *cell),
                "tp": 1,
                "dp": 1,
                "pp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "concurrency": c,
                "isl": p,
                "osl": out,
                "single_batch": False,
            }
        )
    return {"points": points}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("commit")
    cli.add_argument("date")
    args = cli.parse_args()
    lines = Path("training.jsonl").read_text(encoding="utf8").splitlines()
    corpus = build([json.loads(r) for r in lines], args.commit, args.date)
    Path("corpus.yaml").write_text(
        json.dumps(corpus, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
