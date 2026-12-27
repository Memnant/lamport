"""Check every stored Qwen3 tensor against the pinned BF16 checkpoint, on CPU."""

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from gguf import GGUFReader

SOURCE = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
NAMES = {
    "input_layernorm": "attn_norm",
    "mlp.down_proj": "ffn_down",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.k_norm": "attn_k_norm",
    "self_attn.k_proj": "attn_k",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.v_proj": "attn_v",
}


def key(name):
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    prefix, layers, n, sub = name.split(".", 3)
    if (prefix, layers) != ("model", "layers") or not 0 <= int(n) < 28:
        raise ValueError(f"Unknown tensor {name}")
    return f"blk.{n}.{NAMES[sub.removesuffix('.weight')]}.weight"


def digest(p):
    hasher = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify(original, model):
    if digest(original) != SOURCE:
        raise ValueError("Wrong checkpoint")
    with original.open("rb") as raw:
        size = struct.unpack("<Q", raw.read(8))[0]
        header = json.loads(raw.read(size))
        header.pop("__metadata__", None)
        start = raw.tell()
    gg = GGUFReader(model)
    if gg.fields["general.architecture"].contents() != "qwen3":
        raise ValueError("Wrong model family")
    tensors = {t.name: t for t in gg.tensors}
    if not len(gg.tensors) == len(tensors) == len(header) == 310:
        raise ValueError("Tensor count mismatch")
    counts = Counter()
    payload = hashlib.sha256()
    for source, spec in sorted(header.items()):
        name = key(source)
        t = tensors.pop(name)
        shape = tuple(spec["shape"])
        if spec["dtype"] != "BF16" or tuple(t.shape[::-1]) != shape:
            raise ValueError(f"Shape or source type mismatch in {name}")
        a, b = spec["data_offsets"]
        n = int(np.prod(shape))
        if (b - a) != 2 * n:
            raise ValueError(f"Byte length mismatch in {name}")
        typ = "F32" if len(shape) == 1 else "F16"
        dtype = np.dtype("<f4" if typ == "F32" else "<f2")
        if t.tensor_type.name != typ or t.data.dtype != dtype:
            raise ValueError(f"Unexpected conversion in {name}")
        src = np.memmap(original, dtype="<u2", mode="r", offset=start + a, shape=(n,))
        dst = t.data.ravel()
        counts[typ + "_tensors"] += 1
        counts[typ + "_elements"] += n
        payload.update(name.encode("ascii") + b"\0")
        for i in range(0, n, 1048576):
            section = slice(i, min(i + 1048576, n))
            bits = src[section].astype("<u4") << np.uint32(16)
            want = bits.view("<f4").astype(dtype)
            got = dst[section]
            if not np.isfinite(got).all() or not np.array_equal(want.view("u1"), got.view("u1")):
                raise ValueError(f"Incorrect converted values in {name} after index {i}")
            payload.update(got.view("u1"))
    if tensors:
        raise ValueError("Unexpected extra tensors")
    return dict(
        source_sha256=SOURCE,
        gguf_sha256=digest(model),
        payload_sha256=payload.hexdigest(),
        counts=dict(sorted(counts.items())),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("model", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.original, args.model), indent=2))
