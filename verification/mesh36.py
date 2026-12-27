"""Replay all three Engine searches from test_mesh36_resident_and_derated.

From each repository root, run in that checkout's development environment.
Supply a new file path for the deterministic JSON lines, then compare the two files.
"""

import hashlib
import json
import runpy
import sys
from pathlib import Path

from lamport import _core, sizing


def inputs():
    fixture = runpy.run_path("tests/python/test_silicon_n7_mesh36.py")
    machine, best = fixture["_winner"]()
    yield "nominal", machine, 4096, best["tpot_s"]
    yield "longer", machine, 4160, None
    reduced = sizing.vary(machine, "peak.fp8", 126e12)
    reduced = sizing.vary(reduced, "tier.sram.read_bytes_per_s", 3e12)
    reduced = sizing.vary(reduced, "tier.stacked_dram.read_bytes_per_s", 0.9 * 2.25e12)
    reduced = sizing.vary(reduced, "level.card.bytes_per_s", 0.9 * 168e9)
    yield "derated", reduced, 4096, None


def main(path):
    if not Path(_core.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("build the extension in this checkout with maturin develop")
    model = "models/llama-3.1-70b/config.json"
    req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    first_capacity = None
    with path.open("xb") as out:
        for name, machine, length, expected in inputs():
            cm = _core.CostModel.from_machine_json(model, json.dumps(machine))
            state = json.dumps({"contexts": [float(length)] * 32})
            result = cm.search(req, state, 8, [1], "engine")
            best = json.loads(result)["best"]
            plan, step = best["plan"], best["step"]
            split = (plan["tp"], plan["dp"], plan["pp"])
            caps = step["capacity_used"]
            if split != (8, 1, 1) or not step["feasible"] or not step["realisable_engine"]:
                raise ValueError(f"{name}: unexpected placement")
            if caps["host"] or not 0 < step["tpot"] <= 0.010:
                raise ValueError(f"{name}: capacity or time")
            if expected is not None:
                first_capacity = caps["stacked_dram"]
                if abs(step["tpot"] - expected) > 1e-6 * expected:
                    raise ValueError("nominal TPOT")
            if name == "longer" and caps["stacked_dram"] <= first_capacity:
                raise ValueError("expected more memory at longer context")
            print(name, length, split, step["tpot"])
            # Compare the complete original search result, without reserializing.
            out.write(result.encode() + b"\n")
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
