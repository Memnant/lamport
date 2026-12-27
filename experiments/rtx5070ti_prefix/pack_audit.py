"""Make the compact replay file from local capture folders. Do not copy engine logs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from capture import ORDER, pack
from corpus import verify_rows
from serve_local import require


def profile(path):
    text = path.read_text(encoding="utf8", errors="replace")

    def match(pattern):
        result = set(re.findall(pattern, text))
        require(len(result) == 1, f"missing or ambiguous profile field {pattern}")
        return result.pop()

    return {
        "backend": match(r"Using (\w+) backend\."),
        "version": match(r"vLLM API server version ([0-9.]+)"),
        "graph_sizes": json.loads(match(r"""['"]cudagraph_capture_sizes['"]:\s*(\[[0-9, ]+\])""")),
        "graph_gib": float(match(r"Graph capturing finished in [0-9.]+ secs, took ([0-9.]+) GiB")),
        "batch_limit": int(match(r"max_num_batched_tokens=(\d+)")),
        "prefix": match(r"enable_prefix_caching=(True|False)") == "True",
        "kv_tokens": int(match(r"GPU KV cache size: ([0-9,]+) tokens").replace(",", "")),
        "kv_dtype": match(r" kv_cache_dtype=(\w+)"),
        "dtype": match(r" dtype=torch\.(\w+)"),
    }


def compact(data, n, inputs, outputs):
    require(verify_rows(data["records"], n, inputs, outputs) == data["summary"], "stale summary")
    return [
        [row[k] for k in ("start_s", "first_s", "end_s", "generated")] for row in data["records"]
    ]


def bundle(folder, block, pos):
    raw = (folder / "trials.jsonl").read_text(encoding="utf8").splitlines()
    require(len(raw) == 6, "incomplete arm")
    head, main, *phases = map(json.loads, raw)
    require(
        head["arm"] == ORDER[block][pos] and (head["block"], head["position"]) == (block, pos),
        "wrong order",
    )
    main = main.copy()
    c = main["client"].copy()
    first = c["records"][0]
    main["times"] = compact(c, len(c["records"]), first["prompt_tokens"], first["output_tokens"])
    main["client"] = {k: v for k, v in c.items() if k != "records"}
    for row in phases:
        row["times"] = compact(row, row["count"], row["prompt"], row["out"])
        del row["records"]
    private = folder / "private"
    gpu = json.loads((private / "gpu.json").read_text(encoding="utf8"))
    require(not gpu["abort"], "aborted server")
    samples = [
        [g[k] for k in ("temp_c", "util_pct", "free_mib", "watts", "sm_mhz")]
        for g in gpu["samples"]
    ]
    return {
        **head,
        "profile": profile(private / "engine.log"),
        "gpu": samples,
        "stock": main,
        "phases": phases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("blocks", type=Path, nargs=len(ORDER))
    args = parser.parse_args()
    lines = [
        pack(bundle(base / str(pos), n, pos))
        for n, base in enumerate(args.blocks)
        for pos in [0, 1]
    ]
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
