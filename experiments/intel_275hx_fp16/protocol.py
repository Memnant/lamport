"""Fixed dimensions and timing convention shared by capture and CPU replay."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK = 256 << 20
BLOCKS = 8
REPEATS = 9
WARM = 2
SEEDS = (27511, 27523, 27537)
PROJECTIONS = {
    "qkv": (1024, 4096),
    "out": (2048, 1024),
    "gate_up": (1024, 6144),
    "down": (3072, 1024),
}


def cases():
    # Stream sizes in bytes, projection shapes M,K,N, attention B,Hq,Hkv,S,D.
    items = {"stream": (CHUNK,), "dense": (512, 1024, 4096), "attention": (8, 16, 8, 512, 128)}
    for tag, m in (("decode", 8), ("prefill", 128), ("check_decode", 4), ("check_prefill", 64)):
        for op, (k, n) in PROJECTIONS.items():
            items[f"{tag}_{op}"] = (m, k, n)
    items["check_stream"] = (CHUNK // 2,)
    items["check_attention"] = (8, 16, 8, 1024, 128)
    return items


def order(session):
    names = list(cases())
    start = session * 7
    return names[start:] + names[:start]
