# Reproduce the placement review

Evidence for [Lamport #392](https://github.com/inferphysics/lamport/pull/392) after [#403](https://github.com/inferphysics/lamport/pull/403) changed the placement solver's stopping rule. The patch lives one commit below this verification branch. OpenAI Codex wrote, ran and documented these checks for Memnant with permission.

**10,123 matching records and 19 incomplete pairs out of 10,142.** All 5,071 inputs in the targeted HAL mode yielded comparable, byte-identical records. All three standard HAL search benchmarks had winners. The Engine cases with no result reached the same solver limit on both sides. These do not count as matches.

| Searches | HAL matches | Engine matches | Paired limits, Engine only |
| --- | ---: | ---: | ---: |
| Rebalanced | 1,682 | 1,676 | 6 |
| Even | 1,682 | 1,678 | 4 |
| Bounded Exact | 25 | 22 | 3 |
| TTFT-limited | 1,682 | 1,676 | 6 |

The match count includes 6,286 cases with a winner and 3,837 that returned no feasible plan. The bounded Exact set includes 14 searches returning at least one explicit partition, including winners or ties. The four-stage stress inputs returned PP4 in both modes. The TTFT limit excluded 600 unrestricted winners. Among complete pairs, the capped search returned a different winning plan in 30 cases and no feasible plan in 570 cases that had an unrestricted winner. 6 pairs of unrestricted and limited inputs could not be assessed because one or both searches hit a solver limit.

### Local timings

| Benchmark | Before | After | Time change |
| --- | ---: | ---: | ---: |
| `search/dense-405b-h100x64` | 72.736 ms | 16.819 ms | -76.88% |
| `search/dense-405b-sn40l-64` | 146.415 ms | 64.432 ms | -55.99% |
| `search/moe-1t-h100x1024` | 18.363 ms | 7.913 ms | -56.91% |
| `step/dense-70b-corsair` | 4.180 µs | 4.181 µs | +0.03% |
| `step/dense-70b-per-layer` | 8.528 µs | 8.592 µs | +0.75% |
| `step/deepseek-v3-ep-sn40l` | 288.667 µs | 288.165 µs | -0.17% |

A positive percentage is a slowdown. The three independent step benchmarks provide controls. These are elapsed times for planner operations on the laptop. CI results determine the contest score.

- [Per-mode counts, digests and incomplete rows](summary.json) · [short comparison](quick.json) · [limit reproductions](LIMITS.md)
- [Rust witness](equivalence.rs) · [byte comparison](compare.py) · [validation tests](test_compare.py) · [summary check](report.py)
- [Raw Criterion samples](readings.jsonl) · [timing calculation](timings.py)
- [Python checks, failures and controls](PYTHON.md) · [optional diagnostic](wall.py)

## Start here

Use Linux, Bash, Git, Python 3.10 or newer and [the project's build dependencies](../CONTRIBUTING.md#setup). My environment was Ubuntu 24.04.1 under WSL2 on a Core Ultra 9 275HX with 24 visible processors, Python 3.12.3 for the comparator, CPython 3.12.16 for the passing pytest run, Rust 1.101.0, GCC 13.3 and libclang 18. Locked dependencies include highs-sys 1.16.0 and Criterion 0.8.2. All searches ran locally on CPU. Machine names identify planner inputs. No inference engine was started.

```bash
git clone -b verify-mask-search-v2 https://github.com/Memnant/lamport.git lamport-check
cd lamport-check/verification
set -euo pipefail
before_rev=9d228521a62dba533304821c76d2f2e66f4b4c98
after_rev=ab8afdc50eff2a48fcd624e6a9d7dfeb8a4e6510
test "$(git rev-parse "$after_rev^")" = "$before_rev"
git diff --stat "$before_rev" "$after_rev"
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_BUILD_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
unset CARGO_TARGET_DIR
here=$PWD
work=$(mktemp -d)
echo "$work"
python3 -B test_compare.py
python3 -B timings.py
```

## Compare the searches

Each binary reads its own model and machine files relative to the crate directory recorded at compilation. Keep both source trees in place until the comparisons finish. In my runs I reused separate Cargo dependency caches and rebuilt the crate and example on both sides. These commands start with empty targets.

```bash
build_witness() {
    tree="$work/$1"
    mkdir "$tree"
    git -C .. archive "$2" | tar -xf - -C "$tree"
    mkdir -p "$tree/crates/lamport-core/examples"
    cp equivalence.rs "$tree/crates/lamport-core/examples/"
    (cd "$tree" && cargo build -p lamport-core --example equivalence --locked --release)
}
build_witness before "$before_rev"
build_witness after "$after_rev"
before="$work/before/target/release/examples/equivalence"
after="$work/after/target/release/examples/equivalence"
```

The short check includes the three benchmark inputs, four-stage results, explicit stage partitions, several ordered ties, six TTFT-limited searches and an infeasible search. Only the full check verifies that the ceiling excludes an unrestricted winner. Its 16 rows all matched a separate run on the same two builds. The expected per-set digests are in [quick.json](quick.json).

```bash
for suite in rebalanced even exact ttft
do
    case "$suite" in
        rebalanced|even) ids=0,2,4 ;;
        exact) ids=14,42,48,49 ;;
        ttft) ids=0,1,4,5,2362,2363 ;;
    esac
    python3 -B compare.py "$before" "$after" --suite "$suite" --ids "$ids" \
        --out "$work/short-$suite" --jobs 2
done
python3 -B - "$work" <<'PY'
import json, sys
from pathlib import Path
for name, expected in json.loads(Path("quick.json").read_bytes()).items():
    file = Path(sys.argv[1]) / f"short-{name}" / f"{name}-subset.json"
    if json.loads(file.read_bytes()) != expected:
        raise SystemExit(f"short check differs for {name}")
print("All four short summaries match")
PY
```

The full check takes much longer. It runs one process per side per ID, baseline first, with five independent pairs in flight. Each process has a one-hour timeout. Output goes into a new directory. **Exit 3 means incomplete.** Both commands below should make the missing results visible. A match to the saved summary can still have missing comparisons. To inspect a single returned plan, use the last two commands with a successful ID.

```bash
rc=0
python3 -B compare.py "$before" "$after" --suite all --out "$work/all" --jobs 5 || rc=$?
echo "comparison exit $rc"
if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]
then
    exit "$rc"
fi
rc=0
python3 -B report.py "$work/all" --check summary.json > "$work/regenerated.json" || rc=$?
echo "summary exit $rc"
if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]
then
    exit "$rc"
fi
LAMPORT_WITNESS=exact "$before" --id 14 > "$work/a.json"
LAMPORT_WITNESS=exact "$after" --id 14 > "$work/b.json"
cmp "$work/a.json" "$work/b.json"
```

### Coverage

- **Rebalanced, Even, TTFT.** Each set has 44 model configs × 38 machines × 2 modes, plus six scaled benchmark cases and fourteen stress cases. IDs 0, 2 and 4 in Rebalanced are the official Hal benchmark inputs. IDs 1, 3 and 5 are their Engine counterparts. The cluster level follows the synthetic assumption in the upstream benchmark.
- **Inputs.** The regular matrix uses batch 8, context 4,096, uncalibrated defaults, groups 1/2/4, and synthetic formats selected by the witness. The model's native checkpoint need not have that format. Searches apply engine-profile filters only in the dedicated stress case. Static vLLM and SGLang launch descriptions preserve refusals.
- **TTFT.** Call `search_within` with rebalanced stages. Select the same prompt and ceiling for each pair of modes, cycling through 128 tokens / 5 ms, 512 / 50 ms, 2,048 / 1 s and 8,192 / 4 s. After the search, recompute unloaded TTFT for the unrestricted winner and every returned restricted plan using the solver's own `analysis::unloaded_ttft` helper. For the cross-set counts, pair the rows by ID, check the remaining inputs for identity and leave incomplete rows out of the effect analysis.
- **Exact.** Bound the regular subset to six models × four machines × two modes, PP at most two. Another two cases use 32 logical Corsair devices with PP allowed up to four, DP off, group count four and a wide tie band to expose intermediate stages. Both use Llama 3.2 1B. Outer pruning is off for all 50 cases. The partition solver retains its own bounds. The four-stage check looks for a returned PP4 plan. Explicit partitions are counted separately.

### What passes

Each run checks a frozen ordered manifest, using SHA-256 over the UTF-8 lines `id<TAB>key<LF>`. It then compares the entire LF-terminated JSON line for each successful pair. Floats use IEEE-754 bit patterns. This includes the raw plan, step with layer costs, effective per-layer placement, IR, both launch descriptions, search counters, winner and all returned ties in order. Linux uses `stdbuf -o0` if available. A byte difference, a malformed record, unexpected stdout, an asymmetric failure, a panic propagated to the witness or a timeout fails the run. The comparator ignores stderr from successful processes.

A valid search returning no feasible plan is compared as such. A nonzero exit on **both** sides with identical `ReachedSolutionLimit` reports is recorded separately and contributes no output digest. A limit on an official benchmark is a hard failure. Each per-mode output digest is SHA-256 over the concatenated 32-byte hashes of the compared lines in increasing ID order. The summaries distinguish a different winner, a change to just the tied plans, and loss of feasibility under the ceiling. The comparison covers observable outputs. Discarded candidates, solver internals and global optimality on unseen inputs lie outside its scope.

## Check the original mesh36 failure

[mesh36.py](mesh36.py) replays all three Engine searches in `test_mesh36_resident_and_derated` using a separate native extension in each tree. It compares the original JSON returned by the binding. The two files here matched byte for byte, SHA-256 `1940ef597481f2cb9a6b1dc7d86b78ed7548060fcc67aa89917f4b4779b67536`. Each chose TP8 × DP1 × PP1. TPOT was 9.254 ms at context 4,096, 9.263 ms at 4,160 and 9.351 ms under the reduced rates.

```bash
export UV_PYTHON=3.12.16 MPLBACKEND=Agg
for side in before after
do
    (
        cd "$work/$side"
        uv sync --locked
        uv run --no-sync maturin develop --uv --release
        uv run --no-sync python "$here/mesh36.py" "$work/$side.jsonl"
    )
done
cmp "$work/before.jsonl" "$work/after.jsonl"
sha256sum "$work/before.jsonl"
```

## Time the unmodified benchmarks

Run separately from the correctness checks. The laptop was shared, with no CPU pinning or clock changes. Local results can vary. The project's CI determines the score. I built both copies before measuring and used ABBA ABBA order. The script refits each through-origin slope from the raw time and iteration samples, checks the result against Criterion's point estimate, then compares the median of four slopes per revision. Each interval belongs to its individual run.

```bash
for side in old new
do
    rev="$before_rev"
    if [ "$side" = new ]
    then
        rev="$after_rev"
    fi
    mkdir "$work/$side"
    git -C .. archive "$rev" | tar -xf - -C "$work/$side"
    (cd "$work/$side" && cargo bench -p lamport-core --locked --no-run)
done
i=0
for side in old new new old old new new old
do
    i=$((i+1))
    out="$work/runs/$i-$side"
    mkdir -p "$out"
    (
        cd "$work/$side"
        cargo bench -p lamport-core --locked
        cd target/criterion
        find . -type f -path '*/new/*.json' -print0 | xargs -0 -r cp --parents -t "$out"
    )
done
python3 -B timings.py --capture "$work/runs" --save "$work/my-readings.jsonl"
```
