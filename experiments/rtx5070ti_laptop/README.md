# Vulkan decode on the RTX 5070 Ti Laptop

How well does an affine overhead interpolate to new batch sizes and prompt lengths? On this single Windows laptop the official median absolute relative error fell from **28.7% to 2.9%**. All eight held-out points were feasible. The largest calibrated error was 5.59% at six sequences and 1,536 prompt tokens. These numbers describe this backend, model and grid only. The raw numerical rows include every warm-up and outlier.

Memnant entered [challenge 2](https://github.com/inferphysics/lamport/issues/33#issuecomment-8113206748). OpenAI Codex designed, implemented and ran the experiment and prepared the submission with authorization. The [earlier laptop study](../rtx4060_laptop/) provides a useful reference for resident memory probes, synchronous decode and the kit path. This study measures Vulkan on a different GPU and tests disjoint axes in temporally separate sessions. No prior participant's timings or weights file were used.

## Audit trail

1. [Protocol at f3aa05f](https://github.com/Memnant/lamport/blob/f3aa05f79cb00332b85e728aad65dbea995b5c6d/experiments/rtx5070ti_laptop/PROTOCOL.md) before GPU timing. Hardware measurements use CUDA events, and all model timings use Vulkan.
2. [Pilot](pilot.json) at C=3, ISL=256 plus warm-up. The engine exited successfully. The original parser marked it incomplete on the host input mapping. The updated parser accepts the specific input embedding diagnostic only with the expected 296.75 MiB mapping. This matches the [host input assignment](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-model.cpp) and the dimensions 151,936 × 1,024 × 2 bytes. The original status and numeric rows are retained with the reprocessed engine excerpt. Neither pilot row enters fit or evaluation.
3. [Nine training processes](fit.jsonl) ended at 06:41:24 UTC on 27 December 2026. An initial attempt to start block three found the GPU busy and stopped before creating a process. Subsequent launches were spaced apart. All nine complete processes are included.
4. [Input and calibration SHA-256 at 1abce87](https://github.com/Memnant/lamport/blob/1abce87e2cf36fe581eefbb5c88900b0ee6c5fb2/experiments/rtx5070ti_laptop/freeze.json) at 06:45:19 UTC. The fork copy was read back and checked before the first evaluation launch. The hash of the calibration file differs from the internal `data_sha256`, which covers the serialized parsed measurements.
5. [Eight evaluation processes](heldout.jsonl) ran from 06:46:20 to 06:49:06 UTC. [Recorded data commit](https://github.com/Memnant/lamport/tree/24537ca4288effbfe2fb7377ab5d9f6ab4ea4435/experiments/rtx5070ti_laptop). The clock and hashes document the sequence. They do not constitute third-party attestation.

## Reproduce from the repository root on a CPU

Use the normal [development environment](../../CONTRIBUTING.md#setup) with the Rust extension built. The recorded replay used x86-64 Linux, Python 3.12.3, uv 0.14.0 and Rust 1.101.0. No GPU, model downloads or connection to a model server are needed to score the submitted files.

```bash
set -euo pipefail
x=experiments/rtx5070ti_laptop
m=rtx5070ti-laptop-1
d=$(mktemp -d)
uv run --no-sync lamport check "machines/$m.yaml"
uv run --no-sync lamport calibrate kit "machines/$m.yaml" -o "$d/blank.yaml"
uv run --no-sync python "$x/probe.py" --replay "$x/probe.json" --out "$d/hardware"
cmp "$d/hardware/$m.yaml" "machines/$m.yaml"
cmp "$d/hardware/bandwidth.yaml" "$x/bandwidth.yaml"
uv run --no-sync python "$x/replay.py" fit "$d"
cmp "$d/measurements.yaml" "$x/measurements.yaml"
uv run --no-sync lamport calibrate fit "$d/measurements.yaml" -o "$d/$m.calib.yaml"
cmp "$d/$m.calib.yaml" "$x/$m.calib.yaml"
uv run --no-sync python "$x/replay.py" sensitivity "$d"
cmp "$d/heldout.yaml" "$x/heldout.yaml"
uv run --no-sync python experiments/hackathon/score.py calibration "$d/$m.calib.yaml" "$d/heldout.yaml"
uv run --no-sync pytest -q "$x"
```

`sensitivity` first checks the frozen file bytes, then produces the held-out corpus, reports the eight official predictions and computes the omission diagnostics in temporary files. For the evaluation alone, use `heldout` in place of `sensitivity`. The recorded files use LF. A native Windows CLI may produce CRLF. Use the recorded environment for the byte comparisons. Model or solver changes after the pinned base can also change the exact inputs. For a direct score without rebuilding any files:

```bash
uv run --no-sync python experiments/hackathon/score.py calibration \
  experiments/rtx5070ti_laptop/rtx5070ti-laptop-1.calib.yaml \
  experiments/rtx5070ti_laptop/heldout.yaml
```

## What the fit learned

The [probe](probe.py) checks every output and guard byte on 90 launches. The fastest 768 MiB read gives a 514.944 GB/s path limit. The arithmetic mean of 33 separate read rates was 492.765 GB/s, below that limit. The fastest verified dense FP16/BF16 MMA samples give 65.670 / 65.624 TFLOP/s. These are attained rates for those specific kernels. Utilization factors in the [machine](../../machines/rtx5070ti-laptop-1.yaml) remain assumptions. [Raw probe data](probe.json) include the device's visible and free memory snapshots.

For the nine training shapes, fit the per-shape median of `t_tg / 64` minus the single-stage device prediction using the fitted bandwidth. The measured time advances the whole batch one step. It includes synchronization, host work and logits return. The [kit](measurements.yaml) yielded `c0 = 1.830 ms` and `c1 = 0.0431 ms/sequence`. Neither coefficient was clipped. The reported interval for the slope crosses zero. This is a residual model and does not isolate CPU time. Keep the fixed layer overhead since only one layer count is present.

| Sequences | Prompt | Median ms | MAD ms | Default ms | Calibrated ms | Signed error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 768 | 5.947 | 0.004 | 4.054 | 5.765 | −3.06% |
| 6 | 1536 | 7.242 | 0.019 | 5.080 | 6.837 | −5.59% |
| 10 | 768 | 6.874 | 0.007 | 4.787 | 6.682 | −2.79% |
| 10 | 1536 | 8.346 | 0.013 | 6.497 | 8.470 | +1.48% |
| 12 | 768 | 7.254 | 0.010 | 5.153 | 7.141 | −1.57% |
| 12 | 1536 | 8.982 | 0.012 | 7.206 | 9.286 | +3.38% |
| 14 | 768 | 7.722 | 0.019 | 5.519 | 7.599 | −1.59% |
| 14 | 1536 | 9.708 | 0.027 | 7.914 | 10.102 | +4.05% |

One cell, C=12 at ISL=768, took 12.302 ms in the first held-out block and 7.245–7.291 ms in the other seven. The median includes that slow run. The first training block spent 27.41 s on the excluded 32-token warm-up rows, compared with 1.09 s in the second. Omitting one whole training process at a time and refitting gave 2.813–3.003% median error. Omitting one held-out process at a time with the original fit gave 2.902–2.948%. The omission ranges describe sensitivity to individual launches. Shapes within a process share history and the two sessions may differ in clock state. Peak sampled temperature was 65 °C in each session.

## Repeating the acquisition

See [the protocol](PROTOCOL.md) for grids, sources, hashes, thermal limits and controls. All artifacts were produced locally. The repo includes no model weights, native binaries or user inputs.

- Use the pinned Qwen snapshot with the README, license, configuration, tokenizer and `model.safetensors` in a directory named `Qwen3-0.6B-Base`. Conversion used the b13708 converter and bundled gguf-py, Python 3.12.3, CPU PyTorch 2.11.0, transformers 4.57.6, tokenizers 0.22.2 and NumPy 2.2.6. From that llama.cpp source tree run `python convert_hf_to_gguf.py Qwen3-0.6B-Base --outtype f16 --outfile qwen3-06b-f16.gguf`. With the same gguf-py on PYTHONPATH run `python verify_weights.py Qwen3-0.6B-Base/model.safetensors qwen3-06b-f16.gguf` from the experiment directory, adjusting the two paths. In source-name order, hashing each GGUF name followed by NUL and the corresponding stored bytes gives `54b6e43b0a5ad261c14b31cf5c66fe66b5c9e874892fd72356a0ea18219f2861`. Omitting the model card in a second conversion changed license and tags metadata with all 310 tensor payloads identical. Whole-file equality to the prior study’s GGUF was neither observed nor assumed. Use the complete pinned input to reproduce this GGUF hash.
- Use a separate private data directory with that GGUF, the intact Windows x64 Vulkan ZIP and `vk/` containing the launcher and all its DLLs. The collector verifies each of those against the pinned ZIP. The environment used native 64-bit CPython 3.14.7. No driver or power settings are modified.
- Run `python -I -B probe.py --capture --out capture` once from this directory. `python -I -B collect.py plan --split fit` and `--split heldout` print the exact grids without running them. For each launch run `python -I -B observe.py DATA OUT fit 1`, replacing DATA and OUT with the relevant paths and the final integer with the block number. Use `pilot 1` separately before training. Wait for AC, temperature, utilization and free-memory gates between blocks. Archive and freeze the fit before switching to `heldout`. A fresh study needs its own timestamps and hashes. For newly acquired blocks use the generic `collect.py verify --split fit --out OUT --model-sha256 SHA256` with the full model hash. The replay here deliberately enforces the original freeze.
- Raw JSONL contains one object per process. The `stdout` string holds the original numeric JSONL including line endings, `engine` contains allowlisted setting and placement fragments, `sensors` contains read-only NVML samples and `meta` identifies the inputs and arguments. No free-form console transcript is needed. Repack a recorded split with `python records.py fit OUTPUT.jsonl --from-blocks OUT`. The validation expects all 29 layer assignments and the separate KV streams on Vulkan0, with host-side input mapping and output buffers. It cannot rule out all internal host operations or driver paging.
