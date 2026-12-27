"""Private loopback vLLM endpoints for the laptop experiment. No remote inference."""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from lamport import bench, serve

LABEL = "qwen3-0.6b-base"
HOST = "127.0.0.1"
RESERVATION = "0.55"
FIELDS = "temperature.gpu,utilization.gpu,memory.free,power.draw,clocks.sm"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def gpu():
    binary = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    line = subprocess.check_output(
        [binary, "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits"], timeout=6, text=True
    ).strip()
    require("\n" not in line, "expected a single GPU")
    temp, util, free, power, clock = map(float, line.split(","))
    return dict(temp_c=temp, util_pct=util, free_mib=free, watts=power, sm_mhz=clock)


def get(port, path):
    conn = http.client.HTTPConnection(HOST, port, timeout=10)
    try:
        conn.request("GET", path)
        res = conn.getresponse()
        require(res.status == 200, f"{path} status {res.status}")
        return res.read().decode("utf8")
    finally:
        conn.close()


def sample(port):
    # Sum over the one model and engine, including all successful stop reasons.
    # Ignore histograms' bucket lines. Keep count and sum independently.
    names = {
        "prefix_cache_hits_total",
        "prefix_cache_queries_total",
        "num_preemptions_total",
        "prompt_tokens_total",
        "generation_tokens_total",
        "request_success_total",
        "request_prefill_time_seconds_sum",
        "request_prefill_time_seconds_count",
        "request_queue_time_seconds_sum",
        "request_queue_time_seconds_count",
        "time_to_first_token_seconds_sum",
        "time_to_first_token_seconds_count",
        "request_prefill_kv_computed_tokens_sum",
        "request_prefill_kv_computed_tokens_count",
    }
    out = {}
    for line in get(port, "/metrics").splitlines():
        if not line.startswith("vllm:"):
            continue
        name = re.split(r"[\s{]", line[5:], maxsplit=1)[0]
        if name in names:
            out[name] = out.get(name, 0.0) + float(line.rsplit(None, 1)[1])
    return out


def stop(proc):
    # The child starts its own process group. Only this server and its workers
    # belong to that group. Give vLLM time for an orderly teardown.
    if proc.poll() is None:
        proc.terminate()
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=30)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=6)
        time.sleep(1)


def launch(plan, arm, eager=False, auto_kv=False):
    serve.validate(plan)
    chosen = plan if arm == "P" else bench.baseline_launch(plan)
    serve.validate(chosen)
    require(arm in ("D", "P"), "unknown launch")
    require(chosen["realisable"] and not chosen["unrealised"], "incomplete placement")
    require(chosen["replicas"] == chosen["devices_per_replica"] == 1, "expect one GPU")
    require(chosen["engine"] == "vllm" and not chosen["env"], "unexpected engine settings")
    args = list(chosen["args"])
    if auto_kv:
        i = args.index("--kv-cache-dtype") + 1
        require(args[i] == "bfloat16", "wrong KV type")
        # vLLM 0.11.2 accepts the BF16 model but needs its default 'auto'
        # for KV. Omit this flag on both arms, then validate both commands.
        del args[i - 1 : i + 1]
    common = [
        "--host",
        HOST,
        "--served-model-name",
        LABEL,
        "--gpu-memory-utilization",
        RESERVATION,
        "--enable-prompt-tokens-details",
        "--disable-uvicorn-access-log",
    ]
    if eager:
        common.append("--enforce-eager")
    return {**chosen, "args": args}, common


@contextmanager
def server(root, plan, arm, path, *, eager=False, auto_kv=False):
    path.mkdir(parents=True, exist_ok=False)
    chosen, extra = launch(plan, arm, eager, auto_kv)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    engine = Path(os.environ["VLLM_BIN"]).resolve(strict=True)
    model = Path(os.environ["LOCAL_WEIGHTS"]).resolve(strict=True)
    (cmd,) = serve.commands(
        chosen, str(model), extra, port=port, engine_bin=str(engine), base_env={}
    )
    require(cmd.env == {"CUDA_VISIBLE_DEVICES": "0"}, "unexpected environment")
    key = secrets.token_urlsafe(32)
    env = dict(
        os.environ,
        **cmd.env,
        VLLM_API_KEY=key,
        VLLM_HOST_IP=HOST,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    samples = [gpu()]
    require(samples[0]["temp_c"] < 65 and samples[0]["free_mib"] >= 8100, "no GPU headroom")
    require(samples[0]["util_pct"] < 35, "GPU busy")
    started = time.monotonic()
    finished = threading.Event()
    aborted = []
    with (path / "engine.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd.argv, cwd=root, stdout=log, stderr=log, env=env, start_new_session=True
        )

        def watch():
            while not finished.wait(3):
                if proc.poll() is not None:
                    return
                try:
                    item = gpu()
                    samples.append(item)
                    if item["temp_c"] < 84 and item["free_mib"] >= 1024:
                        continue
                    aborted.append("GPU guard")
                except Exception:
                    aborted.append("monitor unavailable")
                if proc.poll() is None:
                    proc.terminate()
                return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            url = f"http://{HOST}:{port}"
            bench.wait_ready(url, proc, timeout=600)
            seconds = time.monotonic() - started
            yield port, key, seconds, chosen
            require(proc.poll() is None and not aborted, "server did not finish cleanly")
        finally:
            finished.set()
            watcher.join(timeout=9)
            stop(proc)
            (path / "gpu.json").write_text(
                json.dumps({"samples": samples, "abort": aborted}), encoding="utf8"
            )
            if aborted:
                raise RuntimeError(aborted[0])
