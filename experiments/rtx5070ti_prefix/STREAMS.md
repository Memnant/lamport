# Why the faster stream lost more ground at 75% prefix sharing

[Challenge 1, PR #406](https://github.com/inferphysics/lamport/pull/406) ·
[Original report](README.md) · [Frozen plan](FREEZE.md) · [Records](observations.jsonl)

At 16 clients, going from 50% to 75% shared input **narrowed** the
capped plan's extra time waiting for first text in all four pairs. Its
throughput ratio still **fell** in every pair. The relative number of
streams past first text barely changed. The default caught up in speed
per stream.

![Ratios in four launch pairs. The stream ratio stays near 0.52 while the per-stream advantage falls.](stream_windows.svg)

This is a **post hoc** check of the published secondary trials, using
the same 2,560 responses. No new runs, workload selection, fit or change
to the 8-client score of 0.996 (95% interval 0.918–1.088). OpenAI Codex
performed the analysis and checks for Memnant with authorization.

## Reproduce in this directory

Python 3.10+ standard library, no model or GPU. The first command
requires the original record digest, ignoring CRLF conversion.

```sh
python -I -B stream_windows.py
python -I -B stream_windows.py --csv arms > arms.csv
python -I -B stream_windows.py --csv pairs > pairs.csv
python -B -m unittest -v check_windows
python -B draw_windows.py
```

### Check the client intervals

For each phase let T run from the earliest start to the last end, in
seconds. For each request split the interval at the first **nonempty
text**, as recorded by [the client](prefix.py). Call the total time
across clients before that event W and the total after it A. The
unused client time G includes ramp-up, gaps between requests and the
drain. It tells us nothing directly about GPU idle time.

* `16 T = W + A + G`. The code integrates simultaneous counts at every
  start, first text and finish, then checks against sums of intervals.
* `L = A/T` is the time average of open streams past first text. Every
  request produced 128 tokens. The reported mean time per output step
  in seconds is `p = A/(64 × 127)`. The full output rate in tokens/s is
  `R = 64 × 128/T = L × (128/127) / p`.
* Hence for the capped plan P and the default D,
  **R(P)/R(D) = L(P)/L(D) × p(D)/p(P)**. This holds within a pair.
  Multiplying medians need not reproduce the median ratio.

The average of client-side streams is observable. A real batch of
decodes, as modeled by [decision 0021](../../docs/decisions/0021-colocated-occupancy.md),
is a different quantity. These identities describe recorded times.
They cannot predict a new machine or isolate a causal effect of a cap.

| Shared input | P/D rate | P/D streams | D/P mean step time | P/D streams in middle |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 1.008–1.051 | 0.908–0.909 | 1.109–1.158 | 0.880–0.882 |
| 25% | 0.919–0.975 | 0.701–0.702 | 1.309–1.391 | 0.671–0.673 |
| 50% | 0.731–0.778 | 0.523–0.525 | 1.393–1.487 | 0.526–0.528 |
| 75% | 0.660–0.685 | 0.521–0.525 | 1.257–1.315 | 0.526–0.531 |

Ranges span paired blocks 0, 1, 3 and 4. Each block contributes once.
At both high shares there were zero reported preemptions. The observed
stream ratios moved by less than 0.004 within each pair. For a boundary
check, integrate only from the 16th start to the 64th start in each arm.
This drops the initial issue and final drain periods. The same contrast
holds within 0.003. No partial-window token rate is inferred. In block
2 the second default divided by the first gave whole-phase stream
ratios 0.99854 and 0.99937 at the two high shares.

### Account for the extra seconds

Below, subtract D from P at 75% and divide each client-time difference
by 16. These are simultaneous contributions to elapsed time. The first
three numeric columns add to the last before rounding.

| Block | Before first text (s) | After first text (s) | Client gaps (s) | Elapsed difference (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | +4.7865 | −1.5134 | +0.6774 | +3.9506 |
| 1 | +4.7518 | −1.4359 | +0.7030 | +4.0189 |
| 3 | +4.7436 | −1.7216 | +0.6506 | +3.6726 |
| 4 | +4.7358 | −1.5471 | +0.6586 | +3.8473 |

For example, in block 0 moving from 50% to 75% lowered mean step time
from 20.40 to 13.88 ms on D and from 13.72 to 10.90 ms on P. P was
still faster per stream. Its advantage after first text shrank by
1.880 s on the elapsed-time scale. The reductions in its first-text
penalty (1.128 s) and its client gaps relative to D (0.083 s) were
smaller in total.

## Two checks on the archived evidence

**Counter boundaries.** All 40 phases have 64 server observations for
each histogram. Server mean time to first token exceeded client mean
time to first text in 13 phases, by 41.54–452.69 ms. In the other 27,
including all ten 75% phases, it was 3.22–4.98 ms lower. The difference
can change sign. Do not use it to estimate network overhead.

The client uses `perf_counter()`. In vLLM 0.11.2 the
[default arrival time](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/processor.py#L394-L395)
and the [iteration timestamp](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py#L219-L256)
use wall time. [Queue and prefill](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py#L300-L331)
use engine events. No synchronized trace was captured to explain the
discrepancies. All rows remain in the analysis. None of the throughput,
step or stream calculations above use the server histogram times.

**Cache details.** The general [replay](replay.py) checks for a nonempty
positive control and valid block sizes. To verify the stronger
statement in the report, this separate audit requires all 1,920
positive-share responses to report exactly their requested shared
length. All 640 zero-share responses omit the field and their phases
have zero aggregate hits. Missing does not become a measured zero.
The audit also regenerates all 20 distinct workloads, including the
priming inputs, and checks each launch against its input digest.

### Repeating live acquisition

The [runbook](RUN.md) uses two revisions. Set `exp` to the experiment
directory in the [frozen tree](https://github.com/Memnant/lamport/tree/9bd6209a76b3b874e98cfcad426a735ccdfa8291/experiments/rtx5070ti_prefix)
for all five `capture.py block` calls. For just the final packing
command set `completed` to the same relative directory in the
[completed tree](https://github.com/Memnant/lamport/tree/2eb5aae704401b1e860d6e1319c7f6193e324c09/experiments/rtx5070ti_prefix).
The packer was added after the freeze. Keep `work` unchanged.

```bash
python "$completed/pack_audit.py" "$work/observations.jsonl" "$work"/b{0,1,2,3,4}
```

Use the regular replay on fresh runs. This supplement deliberately
tests the claims and exact file from #406 only.
