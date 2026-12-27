# When does a resident batch cap start costing throughput?

Prospective [Challenge 1 entry](https://github.com/inferphysics/lamport/issues/32#issuecomment-8117237899) by Memnant. OpenAI Codex is designing, implementing, running and reporting this experiment with permission. Lamport base `9cd1d4e60ce6be663cbd72cafc1b17ed2aec65da`. This document and the collection code precede fitting and scoring. The plan, fit and its separate measurements will be frozen before any scored block.

## What changes

[Decision 0019](../../docs/decisions/0019-prefix-reuse-planning-input.md) asks for a hardware check of four cache hit fractions. [Issue 376](https://github.com/inferphysics/lamport/issues/376) asks about queueing with resident weights. Here I keep weights on the GPU, vary how much KV the requests can share, and check whether an eight-sequence cap still helps when more clients arrive. This is one laptop. It cannot validate the proposed H100 target or make a comparison with host offload.

The primary comparison uses Lamport's stock random, independently generated prompts. I expect little difference at eight clients. At sixteen, I expect the cap to cost more throughput as prefix reuse frees room for the default scheduler to run more requests. Fewer admitted requests can also change per-token latency. Recording both queue and prefill times should help distinguish these effects.

This is an A/B of the launches, including consequences of their engine defaults. A cap can change CUDA graph capture sizes and the memory profile. Any observed difference cannot be attributed to scheduling alone.

## Before scoring

- Single [RTX 5070 Ti Laptop](../../machines/rtx5070ti-laptop-1.yaml), 12 GB. Use the existing measured hardware file from [#393](https://github.com/inferphysics/lamport/pull/393) and a new serving calibration. No Vulkan decode timings enter the fit. Windows driver 573.24, Ubuntu 24.04 under WSL2, Python 3.12.3, PyTorch 2.9.0+cu128, vLLM 0.11.2. Leave clocks, power and driver unchanged.
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd), original BF16 safetensors SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`. One replica and one device, 4,096-token context limit, BF16 KV and weights.
- On both launches use the same loopback address, served name, 0.55 GPU memory utilization to leave desktop headroom, prompt-token details and no HTTP access log. Disable the optional FlashInfer sampler on both. Leave automatic prefix caching and graph capture at their engine defaults. This WSL build disables pinned memory.
- The plan targets vLLM 0.34.0. Our driver supports CUDA 12.8. The older engine rejected explicit `--kv-cache-dtype bfloat16` during a startup check. Preserve the original plan and baseline. For **both** effective launches omit this option. The default `auto` resolves to BF16 for this BF16 model, checked with the installed version's `get_kv_cache_torch_dtype`. Validate launch files before and after that change. Require the only difference between effective engine settings to be the plan's `--max-num-seqs 8`.
- Compatibility checks used two clients, 192/8 input/output tokens and separate 256/8 probes with 0 or 192 shared tokens. In both arms the latter returned 192 cached tokens on all six requests following a separate prime. The zero-share probe omitted the cached count and reported zero aggregate hits. Startup logs showed 37,776 KV tokens on the default and 50,144 on the cap, with different graph capture lists. These preflight measurements informed the design. None enter training or scoring.
- This machine has no shipped public vLLM calibration. Use one separate default server to measure 12 independent request streams at all combinations of 1, 2, 4 and 6 clients with 320, 832 and 1,600 prompt tokens. Generate 64 tokens. Discard the first C requests by index. Keep max(24, 6C) requests per cell. Python shuffle seed 5070, request seed 31200 plus the zero-based run index. Fit one effective bandwidth multiplier with `lamport calibrate public --params bw --held-out` on run means of TPOT. This absorbs serving costs and is specific to this workload. The folds share the same process and model.
- Use that experiment-local profile through `--calibration public` to create the scored launch for 8 clients at context 4,096. Check one resident split, exact settings, and the unchanged default launch used for training. A change that defeats these checks stops the protocol for review.

## Blocks and primary outcome

Start a fresh server per arm. D comes from `bench.baseline_launch`, P from the frozen plan. Use blocks **DP, PD, DD, PD, DP**. DD measures restart variation. Preserve physical order separately. Always compute plan divided by default, even for PD. Give each server its own log. Run one block at a time on the same laptop. The device is shared with the desktop. Record GPU temperature, clocks, utilization, power and memory at three-second intervals. Do not start under high utilization or inadequate headroom. Thermal and low-memory stops are failures to record.

The first workload on each server uses `bench.requests_from` and `bench.measure` unchanged, with 8 closed-loop clients and 3,968 input plus 128 generated tokens. The first eight requests are warm-ups by index, followed by 80 counted requests. Seed 58000 plus block index matches the inputs within a pair. Warm-ups may overlap counted requests, so server deltas include all 88. Require exact generation counts and no client or server failures.

The first valid DP is the score. Use `bench.compare` with its default bootstrap seed of 0, then `python experiments/hackathon/score.py bench ab.json`. Report its throughput ratio, 95% interval, TPOT and TTFT. Resampling ten time windows describes within-run variation. Report every block separately, the range over the four DP/PD blocks, and DD as second over first. No choice among results based on performance.

## Secondary diagnostic

After the primary on each server, run four 16-client workloads of 64 requests each. Keep the lengths at 3,968 and 128. For k = 0, 1, 2, 3 the first 992k prompt tokens are common. Each setting uses a fresh seed (59000 + 4 × block index + k). Use the same schedule on both arms. The four D/P blocks balance order and immediate carryover.

| Block | Order | k sequence |
| --- | --- | --- |
| 0 | DP | 0, 1, 3, 2 |
| 1 | PD | 1, 2, 0, 3 |
| 2 | DD | 0, 1, 3, 2 |
| 3 | PD | 2, 3, 1, 0 |
| 4 | DP | 3, 0, 2, 1 |

Use a separate priming request with the same prefix and a different suffix, wait for completion, then take the counter snapshot. Require the first private 16-token block to differ for every request. Measure each response from send to first nonempty text and end of stream. Check final SSE usage, lengths and completion. Retain cached counts, per-request times, input digests and server counter deltas. No generated text is needed.

The simple upper bound on distinct tokens for 16 fully populated sequences is `16 × (4096 − s) + s` for shared length s. At the four levels it is 65,536, 50,656, 35,776 and 20,896 tokens. The third level is the first to fit the default's **preflight** KV budget. This bound ignores freeing completed requests and block scheduling. It gives a prediction to check against actual preemption, queue time and cache reuse.

Report per-request cached tokens and aggregate prefix queries and hits separately. An absent per-request value stays missing in the records. Interpret a missing zero only with a working positive control and compatible server counts. Retries may increase scheduler lookups. Include discrepancies. Report queue and prefill time as separate histogram sum/count deltas, and TTFT as observed by the client. Compare the 75% vs 0% change in P/D throughput within each block. These are diagnostics, outside the prize score.

## Integrity

Retain every complete pair. For a failed server, partial stream, short generation or invalid counter, preserve the attempted run privately and report its failure. Repeat the affected block with the same inputs and order. If only an auxiliary phase fails, keep a valid primary, flag the gap and label any additional collection. No performance-based exclusions. Recompute results offline from client records. Keep private startup logs, paths and transient ports off the public branch. Publish only the local model label, timing data, selected hardware and engine fields, inputs, scripts and reproducible environment information.
