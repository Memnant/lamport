# Synchronous Vulkan decode on one RTX 5070 Ti Laptop GPU

This is the prospective protocol for [challenge 2](https://github.com/inferphysics/lamport/issues/33#issuecomment-8113206748). Memnant is the entrant. OpenAI Codex is conducting the work with authorization. The base for the scorer is `e75f9d8294c0b3a263f90e3c5d8f0818a4b5f327`. The question is whether an affine overhead fitted on a range of prompt lengths and batch sizes predicts the time per synchronized decode step for **unseen values of both** in a later session.

The starting point is [the RTX 4060 Laptop study](../rtx4060_laptop/PROTOCOL.md). This run uses a separate device and Vulkan backend, a constant per-sequence capacity, full position rotation within each split and a one-way boundary between fit and evaluation. The only preflight model shape will be three sequences with 256 prompt tokens and 64 decode steps, plus the normal warm-ups. That shape serves to verify compatibility and parse the logs only. At protocol freeze we have enumerated the devices, converted and checked the weights and run CPU tests. No decode or hardware-probe timings have been collected. Log parser fixes will retain a record of affected runs.

## Inputs

- Windows x64, one NVIDIA GeForce RTX 5070 Ti Laptop GPU, NVIDIA 573.24. Leave driver, clocks and power mode unchanged. [NVIDIA's comparison](https://www.nvidia.com/en-us/geforce/laptops/compare/) lists 12 GB GDDR7 with a 192-bit bus. Report device-visible capacity and free and total bytes on this host separately.
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd), `model.safetensors` SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`. Use the official b13708 `convert_hf_to_gguf.py` with `--outtype f16`. The measured file has SHA-256 `09a3dc00951e7ff3f1336acc943fd53fa545c37bf29c289503835b62fcce4580`. All 197 matrices are FP16 and 113 one-dimensional tensors are FP32. Each element was checked against the BF16 input rounded to the destination type.
- [llama.cpp b13708](https://github.com/ggml-org/llama.cpp/releases/tag/b13708) Windows x64 Vulkan archive SHA-256 `0a3da03bb171c3e587044b727765617c1822f0198318dd86b9f4476a761bb680`, commit `237d04487aef89b40e1b564bda5843308ac71b48`. Use the official `llama-batched-bench.exe`. Check the expected adapter, layer map and offload summary, buffers, F16 KV and backend logs. Input embeddings may be host-mapped. No assumption about unseen driver paging or execution of every individual op.

## Hardware, separate from decode

Use the CUDA Driver API to characterize the same physical GPU. Each fixed measurement has 4 warm-ups and 11 timed CUDA events. Check all outputs and guard bytes on every launch. Include the warm-ups in the record and exclude them from estimation.

- FP16 and BF16 dense MMA with FP32 accumulation, `m16n8k16`, 8 blocks per SM, 128 threads per block, 2,048 iterations of 8 independent accumulations per warp. Use the fastest checked event per format for attained peak FLOP/s. Keep the three utilization factors from the prior laptop profile labelled assumed.
- Stream 768 MiB with 512 blocks of 128 threads and take bytes divided by the fastest checked time as an independent attained read ceiling. Fit the GDDR tier on all 33 reads of 256, 384 and 512 MiB. Each allocation must span at least four times L2. Report the fit mean and the separate path limit. These are resident payload rates including the kernel's reduction work. They do not describe the theoretical pin rate.

## Decode design

Use a fresh process for each block. Run one split at a time.

| Split | Concurrent sequences | Prompt lengths | New steps | Blocks |
| --- | --- | --- | ---: | ---: |
| Fit | 4, 8, 16 | 512, 1024, 2048 | 64 | 9 |
| Held out | 6, 10, 12, 14 | 768, 1536 | 64 | 8 |

Take each Cartesian product in every block. Each axis interpolates within the training range. With zero-based block `k`, rotate the concurrency list left by `k % nC` and the prompt list by `(k // nC) % nP`. Each shape occupies each measured position exactly once in its split. Prefix the prompts with 32 as a warm-up for every concurrency in addition to the benchmark's internal warm-up. Record these 32-token rows but give them zero weight. There are 81 fit and 64 held-out observations.

Use `-dev Vulkan0 -sm none -mg 0 -ngl 99 --fit off -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 --poll 0 --poll-batch 0 -b 2048 -ub 512`. Fix the capacity to `2304 × max(concurrency)` so each stream has 2,304 cells after alignment. No shared prompts or separate per-sequence decoding. Use the [native synthetic token stream](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/batched-bench/batched-bench.cpp) with no private input, sampler or text. The pseudo-random stream advances across rows in a process. The token IDs can change with row position.

- For each row take `t_tg / 64` seconds. The [timed loop](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/batched-bench/batched-bench.cpp#L177-L224) advances all sequences together. Include host calls, synchronization and logits return. Exclude model load and prefill. The unit of replication is one process per shape.
- Run on AC only. Start a decode block below 61 °C with at least 7 GiB reported free and at most 15% GPU utilization. Sample board temperature during decode. Abort at 78 °C, loss of AC, telemetry failure or a 150 s timeout. Keep failed attempts and record why. Wait for the start conditions before resuming. Never replace a successful block, discard an outlier or select the fastest decode run.

## Fit and holdout

1. Take the per-shape median across all scheduled fit blocks. At `isl + osl/2` and the recorded batch size, obtain the single feasible stage time from the bandwidth-only calibration. Use `lamport calibrate fit` once on those nine paired times and all 33 training bandwidth observations. Estimate only the fixed step residual and its concurrency slope over the device prediction. Keep layer overhead fixed. Report both fitted coefficients and any clamping applied by the cost model. The residual can include backend and model error.
2. Record the fitted configuration's file hash **before launching the first held-out process**. No refit, offset or shape selection based on held-out results.
3. Score all eight medians via the unmodified `python experiments/hackathon/score.py calibration` with `single_batch: true`, TP 1, FP16 weights and KV, metric `tpot`, units seconds. Report exclusions, uncalibrated and calibrated predictions, per-shape errors and dispersion, plus a descriptive leave-one-block-out sensitivity check. Further diagnostics are outside the official estimate.

This is a test of one resident model, a particular backend and a narrow interpolation grid. It cannot establish serving latency, prefill performance, other model families, context lengths beyond this range or a universal GPU profile.
