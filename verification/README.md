# Check the placement change

This branch holds the comparison tools and local measurements for [challenge 9](https://github.com/inferphysics/lamport/issues/40). Only `crates/lamport-core/src/cost/placement.rs` changes in the proposed patch. OpenAI Codex wrote and ran this comparison for Memnant.

- Baseline `c8a86f3f4d0616027fc0037fa1c0dbcbd74f9870`
- Patch `43eb3f0a5efe95f6903cc3414d47fcc71e21a0c1`
- Linux x86-64, Ubuntu 24.04.1 under WSL2 5.15.167.4, Core Ultra 9 275HX, 24 visible processors. No GPU, engine or device driver used in planning. Rust 1.101.0, GCC 13.3, libclang 18, locked highs-sys 1.16.0 and Criterion 0.8.2. Shared laptop, scheduling and frequency not pinned. The same thread limits applied to both builds.

Start with a regular clone so both commits are available. Use Bash, GNU tar, Python 3.10 or newer and [the project's prerequisites](../CONTRIBUTING.md#setup).

```bash
git clone -b verify-mask-search https://github.com/Memnant/lamport.git lamport-check
cd lamport-check/verification
set -euo pipefail
before_rev=c8a86f3f4d0616027fc0037fa1c0dbcbd74f9870
after_rev=43eb3f0a5efe95f6903cc3414d47fcc71e21a0c1
git diff --stat "$before_rev" "$after_rev"
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rustc -Vv
python3 --version
work=$(mktemp -d)
echo "$work"
```

## Timings

`python3 timings.py` checks each supplied sample count, re-fits the through-origin slope from iterations and elapsed nanoseconds, and verifies it against the corresponding Criterion point estimate. The summary takes the median of four slopes per revision. Dividing the baseline median by the patched median gives the speed ratio. `readings.jsonl` also contains Criterion's per-run intervals. Each interval applies only to its individual run.

To measure locally, run on an otherwise idle machine with no second benchmark or test suite alongside it. The three `search` cases use the unmodified harness, including its synthetic cluster assumption. The `step` controls measure independent cost calls. Timing covers CPU planning only. The project's CI runner determines the score.

```bash
unset CARGO_TARGET_DIR
export CARGO_BUILD_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=3
for side in old new; do
    rev="$before_rev"
    if [ "$side" = new ]; then rev="$after_rev"; fi
    mkdir "$work/$side"
    git archive "$rev" | tar -xf - -C "$work/$side"
    (cd "$work/$side" && cargo bench -p lamport-core --locked --no-run)
done

i=0
for side in old new new old old new new old; do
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
python3 timings.py --capture "$work/runs" --save "$work/my-readings.jsonl"
```

The recorded runs used pre-fetched dependencies and offline Cargo. Both source trees were unpacked at the baseline, then the changed source was copied into the second tree before compiling. Its SHA-256 was `3c35a6ba45a4bcc9ff6dcee8b6fb42afa1080798e15a4a1967a1a00290ded9ca`. The loop above uses Git archives for both revisions.

## Inspect the ordered results

The local run found 2,131 matching successes and 829 matching infeasible results, with no differences or extra stdout lines. Its aggregate was `ee9b43610470f3382b67172fed87357a8d118580ff32cdccdb9df5a0fecfcf2b`. The Rust witness in this branch has LF line endings and no extra trailing blank line. Run the comparison separately from timing. The six-case smoke test comes first. Its aggregate was `9fcb224d1e45e73f6ae01499fd67f46fd3ea13edd27d04f6ffb3f239c4799202`.

```bash
build_witness() {
    local tree="$work/$1"
    mkdir "$tree"
    git archive --format=tar "$2" | tar -xf - -C "$tree"
    mkdir -p "$tree/crates/lamport-core/examples"
    cp equivalence.rs "$tree/crates/lamport-core/examples/"
    (
        cd "$tree"
        CARGO_TARGET_DIR="$tree/target" cargo build --locked --release -p lamport-core --example equivalence
    )
}
build_witness witness-before "$before_rev"
build_witness witness-after "$after_rev"
before="$work/witness-before/target/release/examples/equivalence"
after="$work/witness-after/target/release/examples/equivalence"
python3 compare.py "$before" "$after" --suite bench --jobs 1
python3 compare.py "$before" "$after" --suite all --jobs 3
```

Keep both trees available while testing. Each witness reads its own model configs and machine YAML files relative to the crate directory recorded at compile time. Use the same toolchain, CPU settings and dependency versions on both sides. To inspect a reported ID individually, replace 0 below.

```bash
id=0
"$before" --id "$id" > "$work/before-$id.stdout" 2> "$work/before-$id.stderr"
"$after"  --id "$id" > "$work/after-$id.stdout"  2> "$work/after-$id.stderr"
```

## Scope and interpretation

- The default suite, `bench`, runs six cases. IDs 0, 2 and 4 use the three official Hal search inputs. IDs 1, 3 and 5 run the same scaled workloads in Engine mode. Scaling adds a synthetic cluster level. Machine provenance hashes identify the original YAML.
- `all` adds 2,940 cases spanning the frozen 42 model configs, 35 machines and two modes, then 14 stress cases. The matrix uses batch 8, context length 4,096, uncalibrated defaults and synthetic formats chosen by the witness. Only IDs 2954 and 2955 apply engine-profile filters during search.
- Every call uses `search_with_ties` and `Stages::Rebalanced`. Coverage excludes Even, Exact, TTFT-limited search and intermediate candidates discarded by the search. Launch descriptions use default options. No engine runs. Matching results do not establish correctness on unseen inputs or measure a speedup.
- Each ordered `--list` must match the frozen SHA-256 of its UTF-8 `id<TAB>key<LF>` manifest. For each ID, the comparator runs before then after. Higher `--jobs` values allow independent IDs to run concurrently. There is no built-in time limit.
- One LF-terminated JSON object is required per case and per executable. Linux uses `stdbuf -o0` when available. Separate non-JSON stdout lines are counted and excluded. Mixed or damaged records are never repaired. Stderr is outside the comparison. Failed exits, invalid results, duplicate keys or records and any byte difference fail the run.
- Comparison includes status, statistics, best placement, ordered ties, layer costs, IR and both launch descriptions. Floats are encoded by bit pattern. The two counters separate feasible cases from matching infeasibility. Version and provenance differences count too. On success the aggregate is SHA-256 over the concatenated 32-byte SHA-256 digests of the matching raw JSON lines, including their LF, in increasing ID order.
