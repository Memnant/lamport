# Eight slots at eight clients, and what happens at sixteen

**At the planned load the output rate was 0.996× the vLLM default** (95% interval 0.918–1.088). The first pair ran at 461.97 versus 463.94 output tokens/s. No repeat showed a significant difference by the project scorer.

**At twice the load, prefix sharing changed the trade-off.** With unrelated prompts the capped plan delivered a median 1.025× the default rate. When the requests shared three quarters of the prompt, it delivered 0.668×. Each launch got faster as sharing increased. The default gained more. At 75% sharing the capped server had faster per-token decode but callers waited about 1.52 s for the first token, versus 0.15 s on the default.

This is [Challenge 1](https://github.com/inferphysics/lamport/issues/32#issuecomment-8117237899) on one RTX 5070 Ti Laptop GPU. OpenAI Codex designed, ran and reported it for Memnant with permission. [Protocol](https://github.com/Memnant/lamport/blob/65473bd7b22ad55cce93ec6bd0cb256b9d607890/experiments/rtx5070ti_prefix/PROTOCOL.md) · [training](https://github.com/Memnant/lamport/blob/2b49160d6d2628a94bd63e90530626569206a159/experiments/rtx5070ti_prefix/training.jsonl) · [launch freeze](https://github.com/Memnant/lamport/blob/9bd6209a76b3b874e98cfcad426a735ccdfa8291/experiments/rtx5070ti_prefix/FREEZE.md) · [reproduction](RUN.md).

## Replay without a GPU

Use the Lamport development environment at the [experiment base](https://github.com/inferphysics/lamport/tree/9cd1d4e60ce6be663cbd72cafc1b17ed2aec65da) with this folder in place, or the submitted branch. From the repository root run

```sh
python experiments/hackathon/score.py bench experiments/rtx5070ti_prefix/ab.json
cd experiments/rtx5070ti_prefix
python replay.py
python diagnostics.py
python -m pytest -q test_observations.py
```

The replay checks the calibration inputs, effective launches, order, counter totals, prompt digests and individual timestamps. It rebuilds the first [scorer input](ab.json) and recomputes the other comparisons from [all ten launches](observations.jsonl). There were 3,360 timed requests with exactly 128 generated tokens each, plus 80 primary warm-ups and 40 separate priming requests. No failed, dropped or repeated blocks.

## Primary score at eight clients

One resident BF16 Qwen3-0.6B-Base replica. Each server saw the same 3,968-token inputs as its paired server and a 4,096-token window. **D** comes from `bench.baseline_launch`. **P** adds `--max-num-seqs 8`. Both use a 0.55 GPU memory fraction and the same BF16 model. The frozen launch targets vLLM 0.34.0. To run it on 0.11.2 we omitted the unsupported explicit BF16 KV flag on both arms. The [default follows the model dtype](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/utils/torch_utils.py#L197-L203). Both ran with CUDA graphs, FlashAttention and automatic prefix caching.

The unmodified Lamport client sent independent random token IDs to eight closed-loop clients, with eight warm-ups and 80 counted requests per launch. There were no primary prefix hits or preemptions. The comparison always divides by D, even for PD. DD divides the second default by the first. Block 0 was the preselected primary.

| Block | Start order | First tok/s | Second tok/s | Rate ratio | 95% interval |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 0 | DP | 463.94 | 461.97 | 0.996 | 0.918–1.088 |
| 1 | PD | 459.65 | 466.88 | 0.985 | 0.918–1.052 |
| 2 | DD | 468.72 | 469.98 | 1.003 | 0.930–1.076 |
| 3 | PD | 469.51 | 463.08 | 1.014 | 0.938–1.093 |
| 4 | DP | 470.81 | 457.14 | 0.971 | 0.900–1.043 |

Primary mean time per output token (TPOT) was 15.57 ms with P and 15.46 ms with D. Median time to first token (TTFT) was 201.14 and 200.90 ms. The scorer resamples ten time windows within one launch for throughput. The four D/P ratios ranged from 0.971 to 1.014 across launches. The intervals do not measure restart uncertainty or establish equivalence.

A [separate check with the stock CLI](RUN.md#additional-check-through-the-stock-cli) after the frozen experiment gave 0.995× [0.915, 1.074]. The CLI also flagged a worse p99 TTFT for the plan, 227.3 vs 208.2 ms. Run `python ../hackathon/score.py bench cli.json` here to check that additional pair. It is excluded from the five blocks above.

## Same launch, sixteen clients

![At sixteen clients, the capped plan delivered 102.5%, 94.2%, 76.4% and 66.8% of the default rate as the shared fraction increased.](throughput.svg)

These are separate overload diagnostics. We kept the cap at eight and offered sixteen clients. For each level a separate request primed a fresh prefix, drained fully and was excluded. Then 64 equal-length prompts shared the first 0, 992, 1,984 or 2,976 tokens. Each first private block was different. The settings ran in a counterbalanced order. P and D received identical inputs within each pair.

| Shared | D tok/s | P tok/s | Median P/D | P/D range | DD | D / P median TTFT, ms | D / P mean TPOT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 448.1 | 455.8 | 1.025 | 1.008–1.051 | 1.005 | 2,381 / 2,383 | 18.12 / 16.15 |
| 25% | 511.0 | 478.9 | 0.942 | 0.919–0.975 | 0.997 | 685 / 2,268 | 20.55 / 15.39 |
| 50% | 740.3 | 559.2 | 0.764 | 0.731–0.778 | 1.011 | 157 / 1,892 | 19.56 / 13.59 |
| 75% | 1,045.5 | 698.2 | 0.668 | 0.660–0.685 | 1.009 | 153 / 1,524 | 13.85 / 10.84 |

D and P columns are medians of the four launch summaries per arm. Ratios are calculated within each matched pair first. The 75% minus 0% changes were −34.28, −35.02, −36.61 and −36.94 percentage points, median **−35.81 points**. DD comes from one restart pair shared by all four levels. It provides a check on this host, without bounding all restart variation.

### What changed inside the server?

| Shared | Mean queue time D / P, ms | Mean prefill time D / P, ms | Preemptions D / P |
| ---: | ---: | ---: | ---: |
| 0% | 1,551 / 2,002 | 340 / 141 | 7 / 0 |
| 25% | 959 / 1,872 | 177 / 142 | 11 / 0 |
| 50% | 100 / 1,581 | 94 / 80 | 0 / 0 |
| 75% | 47 / 1,233 | 81 / 77 | 0 / 0 |

Each time is the median of four server histogram means (delta sum divided by delta count). The client TTFT above is a median observed over HTTP. The statistics have different definitions and need not add up. The preemption counts were identical in every run of each arm at that level.

Every default launch reported 37,776 KV tokens. Every capped launch reported 50,144. The [graph settings depend on the cap](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/config/vllm.py#L841-L889). The two launch types logged 51 vs 5 configured capture sizes, maximum 512 vs 16, and 0.51 vs 0.09 GiB of capture memory. The cap changes more than queueing. These data cannot isolate how much of the KV capacity difference comes from each engine choice.

For 16 requests with s common tokens, a simple upper bound on distinct occupied tokens at full length is `s + 16 × (4096 − s)`. This drops from 50,656 at 25% to 35,776 at 50%, the first tested fraction below D's reported capacity. Default preemptions disappear there. The cap still limits admissions even with room to spare. At 75% sharing, mean prefill times differed by about 4 ms and mean queue times by about 1.19 s.

### A trap in the cache counters

At 25%, one default phase had 64 requests × 3,968 prompt tokens = 253,952 tokens. Each response reported 992 cached, a total of **63,488**. The server's prefix counters increased by **1,761,792 queried and 440,448 hit**. Both ratios give 25%. The counters represent 444 whole-prompt lookup equivalents, including 380 extra. The server separately counted **11** preemptions.

In this vLLM version, the scheduler [checks the prefix](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L442-L451) before [trying to allocate slots](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L551-L565). An unadmitted request may be examined again. [Lookup accounting](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L201-L216) counts the request length. [Previously preempted requests](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py#L129-L140) have separate statistics. The aggregates cannot identify every cause of a repeated lookup or quantify GPU work saved.

Use the individual streaming responses for reuse per request. At every nonzero setting all 64 responses reported exactly the requested prefix length. At zero, the [response field is omitted](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/openai/serving_completion.py#L477-L491) and the server reported zero hits. Run `python diagnostics.py --csv` for all 40 phases, including missing fields and excess counters.

## Implication for a planner

At this operating point a sequence cap that looked harmless at the planned client count had a large cost under a burst of cache-friendly requests. When assessing a smaller resident batch for [#376](https://github.com/inferphysics/lamport/issues/376), compare TTFT and admission delay at the offered concurrency using the expected shared fraction, alongside TPOT. Retain both actual KV capacity and request-level cache evidence.

This is one small model, one GPU, a fixed memory budget and synthetic prompts. There is no offload experiment here. This laptop check complements [decision 0019](../../docs/decisions/0019-prefix-reuse-planning-input.md). Its H100 validation and prefill prediction target remain open.
