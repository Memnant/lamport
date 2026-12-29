# Does the L40S calibration transfer to another benchmark?

This is a post hoc check of [#425](https://github.com/inferphysics/lamport/pull/425) at [a8c2dc2](https://github.com/Memnant/lamport/tree/a8c2dc260c2c1201c9791281b5506ef958b8e980). It uses four single-client measurements from a second publisher. No external row enters a fit.

**A fit using only Qwen3 reduced median absolute relative error on Llama from 14.86% to 8.11%.** The direction of the error changed. The default predicts too little time on all four shapes. Both fits predict too much. The remaining error is about 1.7–1.8 ms per output token.

## Four workloads on one L40S

The time columns give measured or predicted median time per output token in milliseconds. The observed values are from the one-factor-at-a-time concurrency sweep in [vedanti02/vllm-optimization-bench](https://github.com/vedanti02/vllm-optimization-bench/tree/78ef7d349dbb650cf5b84c42242d56e680938480). Each workload has 16 completed requests and one vote in the final median.

| Input / output tokens | Observed | Default | All 54 | Qwen3 only, 40 |
|---|---:|---:|---:|---:|
| [256 / 256](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/rows/e7b2c102e5f91e7a.json) | 21.266 | 18.115 | 22.962 | 22.995 |
| [4096 / 128](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/rows/2571a3f17dcb491f.json) | 21.948 | 18.688 | 23.703 | 23.736 |
| [128 / 2048](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/rows/71ebd4db98b78de9.json) | 21.415 | 18.231 | 23.112 | 23.146 |
| [128 / 128](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/rows/837b6b48109a26e7.json) | 21.253 | 18.086 | 22.924 | 22.958 |
| **Median absolute relative error** | | **14.86%** | **7.95%** | **8.11%** |

The [original L40S training data](../../calibrations/public/corpus/serveroofline-vllm.yaml) contain 54 vLLM 0.32.0 workloads from ServeRoofline-Bench. The Qwen3 fit excludes all 14 Llama runs, retaining 17 for 4B, 14 for 8B and 9 for 14B. Both fits use the existing `public.fit_points` settings. The script checks that the predictions stay the same when it reduces the eight-card machine description to a single GPU. Substituting a dummy value for measured TPOT also leaves the predictions unchanged.

For median TPOT, [the predictor](../../python/lamport/public.py#L472) uses input length plus half the output length as context. The four effective contexts are 384, 4160, 1152 and 192 tokens. Three fall below the training range of 1376.5–7871 tokens. All four measurements share one model and one GPU. They give limited evidence about context length and none about multi-GPU communication or concurrent traffic.

## What changed between sources?

- The [external experiment](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/README.md#L42-L51) ran vLLM 0.24.0 on a shared cluster. The [configuration](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/configs/matrix.yaml#L17-L51) selects unsloth/Llama-3.1-8B-Instruct at BF16, with speculative decoding off and KV dtype set to auto. The [published checkpoint configuration](https://huggingface.co/unsloth/Llama-3.1-8B-Instruct/blob/4699cc75b550f9c6f3173fb80f4703b62d946aa5/config.json) matches [the model dimensions here](../../models/llama-3.1-8b/config.json). The [weight](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/config/model.py#L141-L147) and [KV](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/config/cache.py#L75-L76) defaults support the BF16 interpretation. The result rows do not establish the loaded checkpoint revision or the runtime dtypes.
- The [external launcher](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/src/vob/server.py#L29-L66) leaves prefix caching at the vLLM default. The [original experiment](single_gpu_transfer.md) had prefix caching disabled. The engines, hosts and workloads differ. These differences make it impossible to isolate any one effect.
- The [benchmark client](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/src/vob/runner.py#L28-L79) uses the [random request shapes](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/configs/workloads.yaml#L15-L43) with ignored EOS. The counts in each row reproduce the specified mean input length from the difference between total and output token rates, times duration, divided by 16. Output totals equal 16 times the requested output length. For each run, `16 × (mean TTFT in ms + (output length − 1) × mean TPOT in ms) / 1000` agrees with the timed request window (`duration_s`) to within 0.1%. The separate `bench_elapsed_s` field covers the longer benchmark process. The [vLLM metric](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/benchmarks/serve.py#L582-L608) and the [original extractor](extract_single_gpu.py#L137-L138) both divide elapsed time after the first token by the remaining token count, then take the median across requests.
- The [83 result rows](https://github.com/vedanti02/vllm-optimization-bench/tree/78ef7d349dbb650cf5b84c42242d56e680938480/results/L40S/rows) contain nine single-client BF16 runs without speculation. Four belong to the concurrency sweep. The other five are [long-decode controls](https://github.com/vedanti02/vllm-optimization-bench/blob/78ef7d349dbb650cf5b84c42242d56e680938480/configs/matrix.yaml#L74-L79) on another GPU in the same cluster. Their median was 21.4177 ms, close to the primary 21.4155 ms. The controls carry no extra weight.

## Reproduce offline

From this branch with the [Lamport development environment](../../CONTRIBUTING.md#setup) built, run

```sh
uv run --no-sync python experiments/public_calibration/l40s_external.py
```

For the optional input audit, use a local copy of the [benchmark revision](https://github.com/vedanti02/vllm-optimization-bench/tree/78ef7d349dbb650cf5b84c42242d56e680938480). Point `--rows` at its published JSON directory. The audit reads data only.

```sh
uv run --no-sync python experiments/public_calibration/l40s_external.py \
  --rows /path/to/vllm-optimization-bench/results/L40S/rows
```

Replayed on CPU with Python 3.12.16 and NumPy 2.5.5. The [script](l40s_external.py) leaves the original source holdout, score and shipped calibrations unchanged. OpenAI Codex prepared and verified this follow-up for Memnant.
