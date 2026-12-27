# A 2 GiB pool on the Core Ultra 9 275HX integrated GPU

This [machine file](../../machines/intel-275hx-fp16-1.yaml) describes one Intel Graphics device, shared DDR5 and an FP16 OpenCL workload. It gives Lamport a measured working-set budget and three separate rates for the projection and attention kernels. The profile targets the matrix shapes of [Qwen3-0.6B-Base](../../models/qwen3-0.6b-base/config.json). There is no model download, inference server or CPU offload path in this experiment.

OpenAI Codex wrote and ran this work for Memnant with permission. See the [capture plan](PROTOCOL.md) committed before timing, raw [session 0](run-0.json), [session 1](run-1.json), [session 2](run-2.json) and [replay](replay.py).

## Run the checks on CPU

From the repository root after the usual Lamport build, with its locked dependencies, run these commands.

```sh
uv run --no-sync python experiments/intel_275hx_fp16/replay.py
uv run --no-sync lamport check machines/intel-275hx-fp16-1.yaml
uv run --no-sync python experiments/hackathon/score.py machine machines/intel-275hx-fp16-1.yaml
uv run --no-sync pytest -q tests/python/test_intel_275hx_fp16.py
```

The replay needs Python and PyYAML only. It checks the source digests, session identities, case order and shapes, validation counts, timer records and device fields. It recomputes the six rate and capacity fields, then checks the machine file. The optional `--values` switch prints the calculation without reading the machine file. A digest identifies a file. Independent timing requires the hardware.

## How much fits?

Four different numbers matter on an integrated GPU.

| Quantity | Bytes | Interpretation |
| --- | ---: | --- |
| Installed DDR5 | 34,359,738,368 | Two equal modules shared with the host |
| OpenCL global memory | 17,612,996,608 | Driver report for the device |
| Maximum single allocation | 4,294,959,104 | Driver limit for a single buffer |
| Verified pool used by the profile | 2,147,483,648 | Eight simultaneously live 256 MiB buffers |

Available physical memory reported by Windows before allocation was 13.752, 13.938, 14.015 GiB for sessions 0 through 2. After the device fills the corresponding values were 11.761, 11.904, 11.927 GiB. The differences include other activity on the host.

The device wrote a different address-dependent word pattern into every buffer. After all writes finished, the CPU checked every word of every buffer. All eight allocations stayed live while the same pool was reused for the timed work. This validates access to a fixed logical pool. It cannot prove pinning or rule out paging. The budget is intentionally bounded, and a larger allocation may also work. The planner sees only this pool. A second host tier would count the same RAM twice.

The [capacity test](../../tests/python/test_intel_275hx_fp16.py) sizes a single FP16 sequence with TP, DP and PP all equal to one. Each cached token adds 28 layers × 2 arrays × 8 KV heads × 128 elements × 2 bytes = 114,688 bytes. The jump from 1,024 to 2,048 tokens costs 112 MiB. In this revision the planner places 8,330 tokens within the pool (2,147,448,832 bytes) and rejects 8,331 (2,147,563,520 bytes). The test derives the boundary from the planner’s fixed footprint. A real runtime also needs its own memory margin.

## Checks against published numbers

The [Intel 275HX specifications](https://www.intel.com/content/www/us/en/products/sku/242293/intel-core-ultra-9-processor-275hx-36m-cache-up-to-5-40-ghz/specifications.html) list device `0x7D67`, four Xe cores, a maximum dynamic graphics frequency of 1.9 GHz and up to two DDR5-6400 channels. The OpenCL query for [CL_DEVICE_ID_INTEL](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_device_attribute_query.html) returned `0x7D67` and the driver maximum clock was 1,900 MHz in all three sessions. We select this device explicitly. The discrete GPU in the laptop is outside the context.

Windows reported two 64-bit DDR5 modules configured at 6,400 MT/s. If both 64-bit channels transfer at that rate, 2 × 8 bytes × 6.4 billion transfers/s gives 102.4 GB/s, consistent with the [Kingston two-channel example](https://www.kingston.com/en/blog/gaming/ram-speed-vs-capacity). The module records alone cannot establish interleaving or the instantaneous data rate. This conditional ceiling is for the whole interface. Our 79.7185 GB/s input read is 77.85% of that ceiling. The clock and bandwidth comparisons are checks on scale. No theoretical clock multiplier or integer TOPS figure enters the FP16 profile.

## Measured work

| Work | Time, ms | GFLOP/s | Ratio to measured peak |
| --- | ---: | ---: | ---: |
| 8-row decode | 1.491873 | 168.6861 | 0.15862851 |
| 128-row prefill | 4.893644 | 822.8085 | 0.77375009 |
| 512-token attention | 1.015937 | 33.0281 | 0.03105883 |

The fastest dense case was the 128 × 1,024 × 6,144 gate/up projection, **1,063.4034 GFLOP/s**. The streaming median was **79.7185 GB/s**.

The [kernels](kernels.cl) use one in-order OpenCL queue. Each row of [the case list](protocol.py) gets two warmups and nine in-queue kernel times from end minus start timestamps. Each of three fresh processes rotates the order by seven positions and changes the seed. All 567 measured intervals and 126 warmups are in the raw files. Compilation, transfers, launch overhead outside the event and CPU validation are excluded. Each shape contributes its median of the three within-session medians. Session columns below show how much individual launches varied.

| Rate | Session 0 | Session 1 | Session 2 |
| --- | ---: | ---: | ---: |
| Read (GB/s) | 44.911 | 79.719 | 81.298 |
| 8-row decode (GFLOP/s) | 164.114 | 168.721 | 171.830 |
| 128-row prefill (GFLOP/s) | 822.808 | 763.731 | 834.497 |
| 512-token attention (GFLOP/s) | 27.266 | 33.028 | 33.412 |
| Peak (GFLOP/s) | 1063.403 | 1042.020 | 1076.883 |

Session 0 measured the 256 MiB stream first and ran it much more slowly. It stayed in the calculation. The runs do not identify why. Across-session rates are calculated from per-shape medians, so taking a median directly across these columns can give different numbers.

- A stream work item reads 32 vectors of four unsigned words, with adjacent lanes reading adjacent vectors. Count 256 MiB of input per pass. Ignore checksum stores in the numerator. The CPU checks the entire reduced array modulo 2^32.
- The projections model QKV, output, gate/up and down. A query has 16 heads, KV have eight, each of width 128. Shapes use the config’s 1,024 hidden and 3,072 intermediate dimensions. The eight-row kernel reduces partial sums across eight lanes. The 128-row and 512-row cases use 4 × 8 tiles. Inputs, products and accumulators use FP16. For each kernel, compare every final output with a float32 CPU product on bounded ±1/8 inputs. These data check the kernel arithmetic on known inputs. They do not test model accuracy with trained weights.
- Count two FLOPs per multiply-add. Use the fastest of the nine non-check dense rates for the achieved peak. The decode and prefill rates use the sum of the four projection FLOP counts divided by the sum of their respective median times.
- For attention, each of eight sequences has 16 query heads, each pair sharing a KV head. All 512 tokens are visible to one query per head. A single event includes scaled QK, stable softmax and PV. Count 4 × 8 × 16 × 512 × 128 FLOPs for the two products. The kernel converts FP16 inputs to float for the attention arithmetic and reductions, then stores FP16. The largest absolute difference against a float64 CPU reference over the final outputs in all six attention checks was 0.0000303 (limit 0.0001). The attention efficiency expresses a mixed-precision workload relative to the FP16 dense reference.
- For each phase use its rate divided by the unrounded peak. The machine file rounds bandwidth and peak to whole SI units per second and the three efficiencies to eight decimal places. The rates include the effects of memory access for these shapes. They are workload-specific proxies for a planner, with no claim about hardware utilization in an arbitrary runtime.

## Checks outside the fit

The following cases were reserved before timing. Keep the fitted phase rates fixed and divide the work of each check by its corresponding rate. Signed error is (estimate / observed − 1) × 100. A positive error means the estimate was slower. This isolates rate extrapolation from the planner’s other costs.

| Holdout | Observed, ms | Estimate, ms | Signed error |
| --- | ---: | ---: | ---: |
| 128 MiB read | 1.682604 | 1.683645 | +0.06% |
| 4-row decode | 0.807185 | 0.745937 | -7.59% |
| 64-row prefill | 4.052602 | 2.446822 | -39.62% |
| 1,024-token attention | 2.455416 | 2.031874 | -17.25% |

The read rate transferred well across these two sizes. The largest miss was the 64-row prefill check. Halving the number of rows left the four projections taking 4.053 ms in total, much longer than the 2.447 ms extrapolation. For example, the 64-row down projection alone took 1.425 ms compared with 1.411 ms at 128 rows. Keep the profile local to these kernels and shapes. These checks do not measure end-to-end generation latency.

## Capture on the original class of host

Windows x64, CPython 3.12.16, NumPy 2.5.5, PyOpenCL 2026.1.5, Intel driver 32.0.101.6629. Use the 275HX with the same memory configuration and a working Intel OpenCL driver. The script checks for 5 GiB of available system memory at entry. It allocates 2 GiB on the integrated GPU and uses additional temporary CPU arrays. It does not change clocks or driver settings. The script calls Windows CIM for just the CPU model, memory configuration and available physical memory, and saves that information with the OpenCL properties. No account or device serial is needed.

Use a scratch copy in PowerShell. The example makes three separate launches and writes new files outside the repository. An existing output is refused.

```powershell
$target = Join-Path $env:TEMP ("lamport-275hx-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $target | Out-Null
$source = "experiments/intel_275hx_fp16"
foreach ($f in "capture.py","protocol.py","kernels.cl","replay.py") {
    Copy-Item -LiteralPath (Join-Path $source $f) -Destination $target
}
uv venv --python 3.12.16 "$target/venv"
$python = "$target/venv/Scripts/python.exe"
uv pip install --python $python numpy==2.5.5 pyopencl==2026.1.5 pyyaml==6.0.5
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYOPENCL_NO_CACHE = "1"
foreach ($session in 0,1,2) {
    & $python -B "$target/capture.py" $session "$target/run-$session.json"
    if ($LASTEXITCODE) { throw "Capture failed" }
}
& $python -B "$target/replay.py" --values
```

Before session 0 was recorded, an initial run stopped after checking the first attention output. The script tried to convert the first head vector to a scalar when logging a sample (`got[0, 0]` on a three-dimensional result). NumPy raised `TypeError`. No timing file was written. I changed that logging index to `got[0, 0, 0]` and restarted at session 0. The kernels, case order, seeds and estimator stayed fixed. Desktop activity, power state, driver changes and concurrent host memory traffic can affect the result.
