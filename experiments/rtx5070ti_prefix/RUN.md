# Reproducing the laptop measurements

For an offline replay use [README.md](README.md). Live collection needs the original checkpoint and a real GPU. Keep captures outside the checkout because local engine logs can include system paths. The commands assume a bash shell at the repository root with the Lamport environment active. Use [the frozen revision](https://github.com/Memnant/lamport/tree/9bd6209a76b3b874e98cfcad426a735ccdfa8291/experiments/rtx5070ti_prefix) for acquisition. Use the completed entry for packing and replay.

## Environment

- Windows NVIDIA driver 573.24 on a GeForce RTX 5070 Ti Laptop GPU, compute capability 12.0. Ubuntu 24.04.1 on WSL2, kernel 5.15.167.4, Python 3.12.3. One GPU. Intel Core Ultra 9 275HX. The Windows desktop and a separate background CPU check with three low-priority workers shared the machine. All devices, clocks, power and driver settings stayed as found.
- Lamport 0.4.0 at `9cd1d4e60ce6be663cbd72cafc1b17ed2aec65da`. Use its [development setup](../../CONTRIBUTING.md#setup) and checked-in lockfiles. The capture client and replay use this environment. Keep the engine in its **own** environment.
- The official [vLLM 0.11.2 Linux build](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/) and PyTorch 2.9.0+cu128 were installed from binary wheels on PyPI with uv 0.14.0. [Server package versions](server-requirements.txt) include the torch distribution version 2.9.0. The loaded torch module reported 2.9.0+cu128, CUDA 12.8 and `sm_120`. Use a C/C++ compiler and matching Python headers for runtime compilation.
- [Checkpoint files](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) stay local. Use the original BF16 safetensors, config and tokenizer files, without conversion or custom model code. Verify the hashes in [checkpoint.sha256](checkpoint.sha256).

```bash
set -euo pipefail
root=$PWD
exp="$root/experiments/rtx5070ti_prefix"
work=$(mktemp -d)
echo "$work"
: "${LOCAL_WEIGHTS:?Set to the local checkpoint directory}"
export LOCAL_WEIGHTS
(cd "$LOCAL_WEIGHTS" && sha256sum -c "$exp/checkpoint.sha256")

uv venv --python 3.12 "$work/engine"
uv pip install --python "$work/engine/bin/python" --only-binary=:all: \
    --default-index https://pypi.org/simple -r "$exp/server-requirements.txt"
uv pip check --python "$work/engine/bin/python"
export VLLM_BIN="$work/engine/bin/vllm"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$work/engine/bin/python" -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'
```

On the original host the compiler, headers and caches were under private working directories. Compiled kernels were reused across launches. The engine starts on a loopback port with an ephemeral key. Do not set a different engine host, model alias or GPU index. The capture script checks free memory, temperature and utilization via `nvidia-smi` before startup. The original server reported `pin_memory=False` on WSL, an unavailable optional TVM FFI DLPack extension and an NCCL process-group warning at shutdown. All ten launches reported FlashAttention and BF16. The processes were stopped between arms. No inference service is needed for replay.

## Calibration and runs

[FREEZE.md](FREEZE.md) gives the calibration and planning commands. To repeat the frozen comparison, use the checked-in files unchanged. To collect fresh calibration data separately run

```bash
python "$exp/capture.py" training "$work/training"
```

A new fit must cite its own evidence. The original corpus generator uses the commit holding the original timings. Do not attribute new observations to that commit.

For the paired experiment use one fresh output directory per block. Each command runs two fresh servers in the [predeclared order](PROTOCOL.md). Keep the device on AC power with desktop headroom. Run the next block only after the previous one has finished and the GPU is free.

```bash
python "$exp/capture.py" block --block 0 "$work/b0"
python "$exp/capture.py" block --block 1 "$work/b1"
python "$exp/capture.py" block --block 2 "$work/b2"
python "$exp/capture.py" block --block 3 "$work/b3"
python "$exp/capture.py" block --block 4 "$work/b4"
python "$exp/pack_audit.py" "$work/observations.jsonl" "$work"/b{0,1,2,3,4}
```

The packer validates each complete arm and reads only allowlisted numerical fields and backend labels from private logs. To score a fresh acquisition, place the new observations in a separate copy of this experiment in a scratch checkout and run `python replay.py --write-primary /new/path/ab.json` there. Pass that new JSON to the project scorer.

## Audit guide

- Each line of [observations.jsonl](observations.jsonl) is one launch in physical order. For each measured request the four items in `times` are start, first nonempty text, end (all seconds from the client workload's start) and generated token count. The original records were checked for errors, order, requested lengths and complete responses before compaction. Warm-ups are excluded from this array. The primary uses `bench.measure` and `bench.compare`, with the latter's default seed 0. The launcher controls order, metrics and teardown, so it calls those functions directly. The saved URL drops the transient port.
- For the overload diagnostic, `cached` retains the final stream usage field per request, including nulls. The initial prime is separate. SHA-256 covers a compact JSON encoding of the generated token arrays, prime first. Each launch reports four counter differences, one per setting. These exclude the prime. Primary server counters include eight warm-ups. Input token IDs are synthetic. No generated text is published.
- `gpu` stores the samples in acquisition order, each with temperature (°C), utilization (%), free memory (MiB), power (W) and SM clock (MHz). Samples start before process launch and continue at roughly three-second intervals. Peak observed temperature was 74 °C. The smallest observed free memory was 1,828 MiB. No monitor stop occurred.
- `profile.graph_sizes` contains the configured CUDA graph capture sizes reported at startup. Individual graph types can use subsets. Server-side queue and prefill counters use [vLLM's event times](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py#L323-L350). They differ from the client wall clock and do not measure pure GPU kernel time.
- `diagnostics.py --csv` writes the per-phase table. `figure.py` regenerates the static SVG from the paired rates, keeping the restart control separate.

## Additional check through the stock CLI

After [publishing the five blocks](https://github.com/Memnant/lamport/tree/8522341e04821b53c46b796b1b27e7cd39c4eaae/experiments/rtx5070ti_prefix), I repeated the first workload once through `lamport bench ab`. This is a post hoc check of the command path. The primary score, overload series and calibration stay frozen.

Use the same environment and checkpoint as above, a free loopback port and an idle GPU. Start in this folder. Use `$work` as a private scratch directory. The script writes a temporary copy with the same KV compatibility adjustment used throughout. The CLI derives its own baseline from that copy. The server binds to loopback. Use a trusted local machine since the `ab` subcommand does not pass an API key to its client.

```bash
export VLLM_HOST_IP=127.0.0.1
export work
python - <<'PY'
import json, os
from pathlib import Path
from serve_local import launch
plan = json.loads(Path("plan.vllm.json").read_text())
effective, _ = launch(plan, "P", auto_kv=True)
(Path(os.environ["work"]) / "effective.json").write_text(json.dumps(effective, indent=2) + "\n")
PY
(
    cd "$work"
    ln -s "$LOCAL_WEIGHTS" qwen3-0.6b-base
    port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    lamport bench ab effective.json --model qwen3-0.6b-base \
        --concurrency 8 --requests 80 --prompt-tokens 3968 --output-tokens 128 \
        --seed 58000 --port "$port" --startup-timeout 480 --engine-bin "$VLLM_BIN" \
        -o cli.json -- --host 127.0.0.1 --served-model-name qwen3-0.6b-base \
        --gpu-memory-utilization 0.55 --enable-prompt-tokens-details --disable-uvicorn-access-log
)
python ../hackathon/score.py bench "$work/cli.json"
```

The [saved output](cli.json) omits only the transient port from the two URLs. Both arms ran to completion. The CLI scored 0.995× [0.915, 1.074] from 458.81 default and 456.46 planned output tokens/s. Mean TPOT and median TTFT ratios were 1.004 and 1.001. The CLI also flagged a worse p99 TTFT of 227.3 versus 208.2 ms, ratio 1.092 [1.050, 1.110]. With 80 counted requests per arm the tail depends on very few observations. The two servers again reported 37,776 and 50,144 KV tokens. A separate local guard sampled up to 65 °C and at least 1,813 MiB free. Background CPU tests were running during this check.
