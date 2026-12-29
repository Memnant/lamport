"""Offline, post hoc L40S check on a separate vLLM benchmark. See l40s_external.md."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from evaluate import CORPUS, PARAMS, ROOT
from lamport import machine, public

NAME = "l40sx8-pcie"
SOURCE = public.Source(
    url="https://github.com/vedanti02/vllm-optimization-bench/blob/"
    "78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/runs.parquet",
    kind="third-party",
    date="2026-07-02",
    evidence="raw-file",
)
# One-factor-at-a-time (OFAT) concurrency sweep, one client. Durations in ms.
# The ID is the JSON filename stem. Four shapes, one model, one external source.
SHAPES = {
    "chat": ("e7b2c102e5f91e7a", 256, 256, 21.266095799978313),
    "long_prompt": ("2571a3f17dcb491f", 4096, 128, 21.948160436811058),
    "long_decode": ("71ebd4db98b78de9", 128, 2048, 21.41547073619454),
    "saturation": ("837b6b48109a26e7", 128, 128, 21.25266237838898),
}


def check_record(row: dict[str, Any]) -> None:
    """Cross-check requested lengths with independent counters in the result row."""
    _, isl, osl, _ = SHAPES[row["workload"]]
    expected = {
        "status": "ok",
        "completed": 16,
        "total_output_tokens": 16 * osl,
        "bench_timed_out": False,
        "vllm_version": "0.24.0",
        "model_id": "unsloth/Llama-3.1-8B-Instruct",
        "precision": "bf16",
        "kv_cache_dtype": "auto",
        "speculative": "none",
        "chunked_prefill": True,
        "max_num_seqs": 256,
        "concurrency": 1,
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{row['cell_id']}: unexpected {key}")
    seconds = row["duration_s"]
    # Mean TPOT is used only in this duration check. The forecast target is the median.
    serial = 16 * (row["ttft_ms_mean"] + (osl - 1) * row["tpot_ms_mean"]) / 1000
    if not math.isclose(serial, seconds, rel_tol=0.001):
        raise ValueError("request durations do not match a single stream")
    if not math.isfinite(row["tpot_ms_median"]) or row["tpot_ms_median"] <= 0:
        raise ValueError("invalid median TPOT")
    output = row["output_throughput_tok_s"]
    if not math.isclose(output * seconds, 16 * osl):
        raise ValueError("output token count mismatch")
    if not math.isclose((row["total_token_throughput_tok_s"] - output) * seconds, 16 * isl):
        raise ValueError("input token count mismatch")


def audit(directory: Path) -> None:
    """Optional check of the 83 published rows. Repeats have no weight in scoring."""
    rows = []
    for path in directory.glob("*.json"):
        row = json.loads(path.read_bytes())
        if row["cell_id"] != path.stem:
            raise ValueError("row ID does not match its filename")
        rows.append(row)
    if len(rows) != 83 or len({r["cell_id"] for r in rows}) != len(rows):
        raise ValueError("expected the 83 distinct rows at the pinned revision")
    selected = [
        r
        for r in rows
        if (r["precision"], r["speculative"], r["concurrency"]) == ("bf16", "none", 1)
    ]
    for r in selected:
        check_record(r)
    primary = [r for r in selected if (r["source"], r["cell_name"]) == ("ofat", "concurrency")]
    repeats = [
        r for r in selected if (r["source"], r["cell_name"]) == ("interaction", "eagle3_energy")
    ]
    if len(selected) != 9 or Counter(r["workload"] for r in primary) != Counter(SHAPES.keys()):
        raise ValueError("expected four distinct OFAT shapes and five repeat controls")
    for r in primary:
        key, _, _, ms = SHAPES[r["workload"]]
        if r["cell_id"] != key or r["tpot_ms_median"] != ms or r["repeat_idx"] != 0:
            raise ValueError("OFAT measurements differ from the pinned table")
    if sorted((r["workload"], r["repeat_idx"]) for r in repeats) != [
        ("long_decode", i) for i in range(5)
    ]:
        raise ValueError("unexpected repeat controls")
    for field in ("node", "gpu_uuid"):
        if len({r[field] for r in primary}) != 1 or len({r[field] for r in repeats}) != 1:
            raise ValueError(f"multiple {field} values within a group")
        if primary[0][field] == repeats[0][field]:
            raise ValueError(f"expected separate {field} values across groups")
    controls = [r["tpot_ms_median"] for r in repeats]
    print(
        f"83 rows, 4 primary shapes, 5 controls on another card: median {median(controls):.4f} ms"
    )


def predictions() -> dict[str, list[float]]:
    """Fit only the original training corpus. The measured target cannot enter prediction."""
    training = [
        p
        for p in public.load_corpus(CORPUS / "serveroofline-vllm.yaml")
        if p.machine == NAME and p.metric == "tpot"
    ]
    qwen = [p for p in training if p.model.startswith("qwen3-")]
    expected = {"qwen3-4b": 17, "qwen3-8b": 14, "qwen3-14b": 9, "llama-3.1-8b": 14}
    if Counter(p.model for p in training) != expected:
        raise ValueError("unexpected training corpus")
    contexts = [p.isl + p.osl / 2 for p in training]
    if (min(contexts), max(contexts)) != (1376.5, 7871.0):
        raise ValueError("training context range changed")
    base = machine.load(ROOT / "machines" / f"{NAME}.yaml").data
    single = dict(base, device_count=1, topology=[dict(t, devices=1) for t in base["topology"]])
    space = public.space(base, PARAMS, engine="vllm")
    node = public.Predictor(ROOT, base, space)
    card = public.Predictor(ROOT, single, space)
    vectors = [space.start]
    for points in (training, qwen):
        fit = public.fit_points(ROOT, NAME, points, PARAMS, engine="vllm")
        vectors.append(np.array([e.value for e in fit.estimates]))
    output = {}
    for label, (key, isl, osl, ms) in SHAPES.items():
        point = public.Point(
            id=key,
            source=SOURCE,
            engine="vllm",
            engine_version="0.24.0",
            model="llama-3.1-8b",
            machine=NAME,
            tp=1,
            metric="tpot",
            statistic="median",
            value=ms / 1000,
            concurrency=1,
            isl=isl,
            osl=osl,
        )
        values = [node.predict(point, x) for x in vectors]
        if values != [card.predict(point, x) for x in vectors]:
            raise ValueError(f"{label}: prediction depends on node size")
        if values != [node.predict(replace(point, value=1.0), x) for x in vectors]:
            raise ValueError(f"{label}: prediction depends on measured value")
        output[label] = [v * 1000 for v in values]
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=Path, help="also verify a pinned results/L40S/rows directory"
    )
    options = parser.parse_args()
    if options.rows:
        audit(options.rows)
    predicted = predictions()
    print("shape         observed  default   all 54   Qwen 40    (ms per output token)")
    errors = []
    for label, values in predicted.items():
        observed = SHAPES[label][3]
        errors.append([abs(v / observed - 1) for v in values])
        print(f"{label:13} {observed:8.3f} " + " ".join(f"{v:8.3f}" for v in values))
    print(
        "median abs. rel. error " + " ".join(f"{median(v):8.2%}" for v in zip(*errors, strict=True))
    )


if __name__ == "__main__":
    main()
