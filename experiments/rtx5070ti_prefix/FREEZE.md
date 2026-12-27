# Frozen launch and collection notes

As of the freeze commit no scored workloads have been run. This is the plan to compare, including the local public calibration made from [12 separate training runs](https://github.com/Memnant/lamport/blob/2b49160d6d2628a94bd63e90530626569206a159/experiments/rtx5070ti_prefix/training.jsonl). The proposed order, inputs, number of clients, request count, engine settings, scoring and exclusions are unchanged from the [protocol commit](https://github.com/Memnant/lamport/blob/65473bd7b22ad55cce93ec6bd0cb256b9d607890/experiments/rtx5070ti_prefix/PROTOCOL.md).

The training stream has 324 timed requests and 39 warm-ups. All 12 runs passed the client length checks, the server counted the requested number of prompt and output tokens, and the counters showed zero prefix hits. Every run is a separate source line for the leave-one-run-out check. The fitted effective bandwidth factor is 0.87277. The median absolute relative TPOT error was 10.12% before fitting and 4.10% in leave-one-run-out validation. These timings share one server and are separate from the new paired endpoints.

The generated command keeps one GPU and a 4,096-token window. The plan uses a sequence cap of 8. The effective D command leaves it unspecified. Both use BF16 and the KV default described in the protocol. The 0.55 reservation is a serving constraint on this shared machine. The machine file still describes the board, so the planner's 8.95 GiB of KV headroom is not the live server's cache budget.

Changes to the logging code since training add pre-start headroom checks, effective argument checks, two stable reads of counters and histograms after requests complete, and retention of partial timings if a secondary phase fails. A successful primary pair remains valid if a later diagnostic fails. Successful requests use the same timing code. The original training JSONL verifies against the same requested lengths and run totals.

The machine is a shared Windows laptop on AC power under WSL2. The CPU is not dedicated. A separate low-priority CPU comparison with three workers was running during training and may run during the blocks. Keep other GPU inference, builds and performance benchmarks off during paired collection. Use the same process and cache environment for both arms, with compiler caches retained across launches. Record hardware telemetry and the actual KV token capacity and graph capture sizes in each arm. Interpret time differences along with the DD restart control.

Reconstruct the launch from this directory with Lamport installed from the base commit.

```bash
python corpus.py 2b49160d6d2628a94bd63e90530626569206a159 2026-12-27
mkdir -p calibrations/public
lamport calibrate public corpus.yaml --root ../.. --machine rtx5070ti-laptop-1 \
    --engine vllm --params bw --held-out --json \
    -o calibrations/public/rtx5070ti-laptop-1.vllm.calib.yaml > fit.json
lamport plan --model ../../models/qwen3-0.6b-base/config.json \
    --machine ../../machines/rtx5070ti-laptop-1.yaml --engine vllm \
    --concurrency 8 --context 4096 --weights bf16 --kv bf16 --compute bf16 \
    --max-model-len 4096 --calibration public -o plan.json
```

There is no project-wide accuracy index entry for this machine. Verify the calibration file digest against the provenance in both plan files. The effective vLLM commands are produced by `serve_local.launch` using the original plan. This experiment leaves project defaults unchanged.
