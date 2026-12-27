# What the incomplete comparisons mean

[Upstream #403](https://github.com/inferphysics/lamport/pull/403) limits a placement MIP to 20,000 nodes. A feasible incumbent at the limit qualifies only if the relative gap is at most `1e-6`. The search reports a solver error when that check fails. It cannot safely treat that split as infeasible.

These are synthetic, uncalibrated **Engine** searches, with no target profile filter. They are outside the aggregated HAL path. The same cases reached the limit on the upstream revision, before applying the placement change. No plan was available to compare in those rows. The comparison preserves the input slots in [summary.json](summary.json) and exits with status 3 when these limits are the only gaps.

## A small example without the comparison harness

Run from the verification folder after the setup in [README.md](README.md). This copies [a single Rust example](limits.rs) into a fresh baseline archive. It calls the public `CostModel::search_within` function, once per process. The two synthetic cases use batch 8, context 4,096, BF16 KV, groups 1/2/4 and rebalanced stages. Gemma uses MXINT4 on Corsair and GPT-OSS uses BF16 on the Fractile-like system. The optional `uncapped` argument removes the TTFT test only.

```bash
mkdir "$work/minimal"
git -C .. archive "$before_rev" | tar -xf - -C "$work/minimal"
mkdir -p "$work/minimal/crates/lamport-core/examples"
cp limits.rs "$work/minimal/crates/lamport-core/examples/"
(cd "$work/minimal" && cargo build --release --locked -p lamport-core --example limits)
for name in gemma oss
do
    for mode in limited uncapped
    do
        extra=()
        if [ "$mode" = uncapped ]
        then
            extra=(uncapped)
        fi
        rc=0
        "$work/minimal/target/release/examples/limits" "$name" "${extra[@]}" > "$work/$name-$mode.log" 2>&1 || rc=$?
        printf '%s %s exit=%s\n' "$name" "$mode" "$rc"
        cat "$work/$name-$mode.log"
    done
done
```

All four calls on the baseline exited 1 with `Solver("placement solver failed: ReachedSolutionLimit")` on this machine.

## Optional logging in an independent copy

I checked why these cases stopped. [Two log statements](trace.patch) in a separate baseline build report the incumbent, gap, bound and phase. This diagnostic leaves the objectives, node budget and acceptance criteria intact. The paired comparison and benchmarks use the uninstrumented source.

| TTFT ID | Model | Machine | Phase at final failure | Reported relative gap |
| ---: | --- | --- | --- | ---: |
| 625 | gemma-3-4b | corsair-4card | canonical | 2.23351e-5 |
| 1235 | gpt-oss-120b | fractile-like | canonical | 1.00744e-6 |
| 1841 | llama-3.2-1b | corsair-4card | canonical | 6.02741e-3 |
| 2217 | nemotron-3-nano-30b-a3b | corsair-1card | canonical | 1.77019e-5 |
| 2503 | qwen3-0.6b-base | sn40l-8 | time | 1.40036e-3 |
| 3035 | qwen3.5-397b-a17b | sn40l-8 | time | 4.56345e-3 |

[Full recorded numbers](trace-summary.json) come from the last limit in each TTFT run. A single search can reach a limit more than once. Every last incumbent was feasible and its gap exceeded the acceptance threshold. The independent examples and logging used the head of #403 at `1e0e1d3`. It and the merged baseline have the same Git tree `e99ca15bece244fa4ab535afcd0261b808843d85`. The table describes those specific TTFT inputs and cannot be extrapolated to other search settings.

```bash
test "$(git rev-parse "$before_rev^{tree}")" = e99ca15bece244fa4ab535afcd0261b808843d85
here=$PWD
mkdir "$work/trace"
git -C .. archive "$before_rev" | tar -xf - -C "$work/trace"
mkdir -p "$work/trace/crates/lamport-core/examples"
cp equivalence.rs "$work/trace/crates/lamport-core/examples/"
(
    cd "$work/trace"
    git apply --check --unidiff-zero "$here/trace.patch"
    git apply --unidiff-zero "$here/trace.patch"
    cargo build --release --locked -p lamport-core --example equivalence
)
for id in 625 1235 1841 2217 2503 3035
do
    rc=0
    LAMPORT_WITNESS=ttft "$work/trace/target/release/examples/equivalence" --id "$id" \
        > "$work/$id.json" 2> "$work/$id.stderr" || rc=$?
    printf '%s exit=%s\n' "$id" "$rc"
    cat "$work/$id.json" "$work/$id.stderr"
done
```

The patch uses exact line positions and is intended only for the isolated baseline archive above. The witness returns a nonzero exit on a solver error. Raising the gap, retrying until a different result appears or dropping the affected rows would answer a different question.
