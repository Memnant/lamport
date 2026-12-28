# Nine extra bank pairs keep a vocabulary table on the card

**Challenge 8 · $427.21 per four-device card · 9.54094 ms/token.**
On this grid the binding area changes from memory to logic. Three more
pairs per band suffice to cross that boundary. Putting the *wrong* pages
on those pairs can almost quadruple the largest KV read on one port.

[Machine](machine.yaml) · [Silicon inputs](../../silicon/n7-cold-rows.yaml) ·
[Sizing](sizing.json) · [Mapping](layout.py) · [Queue replay](timing.py) ·
[Tests](../../tests/python/test_silicon_n7_cold_rows.py)

This is a design study for Llama-3.1-70B, batch 32, context 4,096, FP8
weights and KV, BF16 compute. The [scorer](../hackathon/score.py) counts
zero assumed silicon inputs. Of the 28 inputs, 20 are estimates, six
come from papers and two cite vendors. Three use range midpoints. The
machine itself is hypothetical. Sustained rates, routing and accuracy
remain unverified.

## Reproduce from the repository root

```sh
e=experiments/cold_rows
s=silicon/n7-cold-rows.yaml
lamport size --model models/llama-3.1-70b --machine "$e/machine.yaml" \
  --prices "$s" --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 2 \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=180.6336e12,206.4384e12,232.2432e12,258.048e12,283.8528e12 \
  -o "$e/sizing.json"
python experiments/hackathon/score.py chip "$e/sizing.json" "$s"
python "$e/layout.py" --all
python "$e/timing.py"
pytest -q tests/python/test_silicon_n7_cold_rows.py
```

The search planned nine of fifteen points. The tests also run the six
it pruned. Each band has 7–11 arrays of 64² MACs. Nine give
`3 × 9 × 64² × 2 × 1.05 GHz = 232.2432 TFLOP/s` per rank, using the
[TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2).
TP4 wins with one group in flight. The engine places part of layer 0's
KV in SRAM. Forcing **all** weights and KV into the stack gives the same
time, leaving all usable SRAM for scratch. Neither plan reads host DRAM.
Derating stack, compute and ring together by 5% gives 9.9772 ms and by
6% gives 10.0700 ms with the hardware held fixed.

## How much capacity changes the result?

The [config](../../models/llama-3.1-70b/config.json) has two untied
vocabulary tables. Give each rank 32,064 rows of each. The
[ordinary engine step](../../crates/lamport-core/src/cost/step.rs) uses
5,617,216 pages of 4 KiB each per rank. For a separate storage check,
keep all 161 RMSNorm vectors in BF16, add one FP32 scale per output row
including both tables, and store one K and one V scale per layer.
A page holds a 64 × 64 FP8 weight tile or 16 consecutive positions
of K **and** V for one request and one local KV head.

| Per rank | FP8 pages | Other pages |
| --- | ---: | ---: |
| QKV per layer | 5,120 | 3 including KV scales |
| O per layer | 4,096 | 8 |
| Gate and up per layer | 28,672 | 14 |
| Down per layer | 14,336 | 8 |
| Two RMSNorms per layer | 0 | 8 |
| Two local KV heads per layer | 16,384 | 0 |
| Each vocabulary shard, once | 64,128 | 32 |
| Final norm, once | 0 | 4 |

Thus `80 × 68,649 + 2 × 64,160 + 4 = 5,620,244` pages. Reserve another
2,560 for the next column, one per request and layer, packing both heads
for up to eight new positions. Total **5,622,804**. The extra column is
a capacity check. The timed step still uses 4,096 positions.

Precedents for [row scales](https://docs.vllm.ai/en/v0.35.0/features/quantization/formats/),
[output head](https://docs.vllm.ai/en/v0.35.0/features/quantization/online/#quantizing-the-lm_head),
[KV](https://docs.vllm.ai/en/v0.35.0/features/quantization/quantized_kvcache/)
and [input lookup on another model](https://github.com/1austinanderson/aa-glm53-flash-rtx-pro-6000/blob/825c3f66ac6b8aede167c241bdde26dda5b2257e/README.md#L226-L237)
motivate this combination. It needs its own conversion and accuracy
checks. Switching just the two tables to BF16 costs another 128,192
pages and breaks residency.

## Isolate the narrow region

As in [ATLAS Table 3](https://arxiv.org/pdf/2604.08044#page=7), a bank
has 1,280 rows of 2 KiB. Pair adjacent banks for a page. Keep the last
64 rows unused everywhere for the engine's 5% reserve. One additional
pair repeated down three planes buys 3,648 usable pages.

* **Uniform 27** pairs per port per plane on 57 ports gives 5,614,272
  pages, short by 8,532. Uniform 28 gives 5,822,208.
* **Mixed** gives 5,647,104. In each band divide 516 pairs among 19
  ports at boundaries `floor(516 × i / 19)`. Ports 6, 12 and 18 get
  28 pairs, the other sixteen get 27. Repeat across three bands.
  The remaining 24,300 pages are free after the extra column.

Place the 5,556,084 sequentially read pages first, then the extra column,
input scales and input table. In the common region take successive
remainders by 57, 27 and 3 for channel, pair and plane. The quotient is
the row. For the suffix subtract the common length and use radices 9
and 3 on the long ports' last pair. `layout.py --all` round-trips
every usable page. No indirection table is needed.

Each port gets 97,475 or 97,476 sequential pages. The maximum is optimal
by counting. In every layer order KV by head, 16-position block, then
request. All 32 last pages for a head use distinct ports. The busiest
port in a full layer reads **288 pages**, also the counting bound.
If the last KV layer instead ended at the last occupied page, 8,532 of
its 16,384 pages would fall on just nine ports. Those ports each get
948 extra pages, peaking at **1,086**. Input lookup can tolerate this
imbalance because even 32 distinct local lookups need at most 96 pages.
The stock scorer has no per-port penalty for either order.

## Price the footprint

Use the [full 36 mm² Micron die](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
and transfer 1.30× in density from [Micron's bits per wafer comparison](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
as in [#437](https://github.com/inferphysics/lamport/pull/437).
Bits per wafer also depend on yield and edges. A custom stacked bank
could need more periphery. At this proxy, 2.5 MiB takes 33,804.09 µm².
Fix width at 124 µm and round height up to 273 µm.

Each band has 86 × 12 banks. Put six rows each side of a strip of
19 fields, each 93 × 45 sites. Count pairs by column, alternating
sides, then take 14 from one side and 13 or 14 from the other on each
port. This keeps a single opening at 28 banks or fewer. Use
[Wang et al., section 2.2](https://www.mdpi.com/2079-9292/12/5/1077) for
6 µm TSV pitch and 3 µm hybrid bond pitch. The bank span is 10,664 µm.
The via strip spans 10,602 µm. Three bands take 10,638 µm vertically.
Round the memory envelope up to 10,665 µm square on the bond grid.

The 4,185 sites in each field cover a budget of 4,096. Provide 1,024
data and 128 control lines. Allocate two spares per four signals using
the count in [Jiang et al. Fig. 1a](https://past.date-conference.com/proceedings-archive/2017/pyear/PAPERS/2012/DATE12/PDFFILES/07.7_2.PDF#page=2).
Mapping signals in order onto surviving sites needs three choices
per signal and handles any two local losses. Three in one group fail.
Add 1,152 power and 1,152 return sites for 4,032 total. This is a site
budget. It gives no yield credit, rail fault guarantee or IR-drop check.

The logic bill in mm² is 74.0484 for compute, 2.2985 for SRAM, 20.08
for two complete [Stratum controllers](https://arxiv.org/pdf/2604.08044#page=10),
9.14 for the two shares of outside-core area from [#414](../../silicon/n7-five-plane.yaml)
and 8.19 for thirteen [RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524).
Alternate ports between controllers, 29 and 28 of 32 used. Twelve pairs
send to the next rank and receive from the previous at 151.2 GB/s
payload. One pair gives the host 12 GB/s.

Logic at **113.75690048 mm²** exceeds the memory envelope of 113.742225.
The [cost model](../../docs/design/silicon-cost.md) prices continuous
area, equivalent here to a 10,665.688 µm square. This leaves no priced
logic slack. Only the 3,096 installed banks per plane count as storage.
That gives 500 bonded
sites per wafer. Snapping the full die to 10,668 µm loses one site.
The modeled full-rate power is 105.69 W per stack. Thermal resistance,
repair logic, control, vector units and routing need physical validation.

| Change one condition | Card USD |
| --- | ---: |
| Selected design | 427.21 |
| Snap the full outline to a pitch | 427.96 |
| Uniform 28 pairs, area lower bound | 438.07 |
| Add two 0.67 mm² vector units | 432.63 |
| Also add 2 × (6.60 NoC + 3.67 control) mm² | 519.82 |
| Transfer 1.25× density, keep bank width | 460.05 |
| Use two vias for every signal and rail, 6,912 sites | 474.00 |
| Charge DRAM wafer and defect yield on every plane | 535.66 |

The uniform bound allows perfect packing of 3,192 unrounded banks plus
57 fields of 4,096 sites under these same proxies. It applies to this
fixed port count and equal depth on all three planes. Other port counts,
processes and different scale formats change the comparison.

## Check the schedule outside the scorer

`timing.py` uses integer ticks of 1/21 ns. At 0.5 Gb/s per pin a port
transfers a page in 64 ns. A 100 ns opening per 13 pages would still
deliver 57.13 GB/s on full groups. The machine budgets 56 GB/s. The
replay charges actual partial groups, every first opening, both norms
and all scales, 96 serialized input pages, and a full last-page
read and write per request and head. The 100 ns gap is a trial value
from the stock path latency.

* Split each array into two 32 × 64 panels. Divide output columns as
  evenly as possible among the minimum number of tiles. For each 64
  steps of K, wait for one 4 KiB page per active panel. Reuse a FIFO
  slot only after its 64 cycles of consumption. For a width `3d+r`
  each band gets d or d+1 pages. Rotate within each band, then route
  at most one surplus page to a missing lane in another band. Store
  the weights in this offline order so each accumulator stays fixed.
  Budget five shift stages and two for handoff, plus 31 + 63 cycles
  of systolic fill and drain per tile.
* Stream KV in alternating 512-page buffers. Wait for the last port
  of each chunk, then allow at least its math time at 60% and a read
  at 4 TB/s. Serving eight query heads per KV head needs independently
  driven row groups or equivalent hardware. Keep the five main phases
  serial. Launch a six-hop ring reduction on each completed O or down
  tile while computing the next. Serialize collectives and charge 200 ns
  per hop. Include the input reduction and three-hop BF16 logits gather.
* Keep the engine's layer compute and collective time as a floor on
  every layer, plus 5 µs per layer and 660 µs on the host. The floor
  binds on all 80 layers in the first row below. Dense tiles may briefly
  exceed 70% utilization. Imposing that cap on each tile changes the result.

| Four FIFO slots per port unless noted | ms/token |
| --- | ---: |
| 64 GB/s during bursts, 100 ns per opening | 9.67023 |
| Three slots | 9.77317 |
| Two slots | 10.30049 |
| 150 ns per opening | 9.74639 |
| Wait for whole projection before reduction | 10.01865 |
| Cap each dense tile at 70% | 10.31589 |
| Attention at 15% if only eight of 32 rows are useful | 10.43866 |
| 56 GB/s plus 100 ns per opening | 9.93297 |
| 40 GB/s and KV reads at 3 TB/s | 12.59798 |

The [scratch check](../../tests/python/test_silicon_n7_cold_rows.py)
budgets 7,164,864 B for projections or 6,592,512 B for attention within
7,969,177 usable SRAM bytes. It reuses space between phases. Two BF16
local logits buffers fit. A full gathered tensor does not, so consume
it in flight. Target 8 TB/s from 128 banks at 64 B/cycle and 1.05 GHz
(8.60 TB/s raw). Simultaneous ingress plus KV consumption can require
7.648 TB/s. The last row reduces both rates to fit within a 6 TB/s transfer budget.
These checks leave bank conflicts, local activation broadcast, FP8
conversion, partial sums, softmax and reduction pipelines open.

## Controls and credit

I replayed these on [f92ef20](https://github.com/inferphysics/lamport/commit/f92ef20d72fa60c203ac3567ff930e535e6721d7)
using the machine, prices and grids at the linked revisions.
Their design notes motivated the controls here. To repeat each run,
use the commands in that revision with its two YAML files as inputs to
this engine. No code from those branches is needed.

| Pinned submission | USD | ms/token | Comparison |
| --- | ---: | ---: | --- |
| [#437](https://github.com/strongkeep-debug/lamport/tree/cf62abbb6d34fa050a3eb1a7d8fd6dd3f24ec916/experiments/split_rows) | 447.66 | 9.22222 | Split buses, different scales, directed ring |
| [#440](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes) | 498.35 | 9.44107 | KV striping and bounded queues |
| [#442](https://github.com/Neutize/lamport/tree/be35d54c1607dfb2190ae3c482c1a48ab52f0739/experiments/paired_planes) | 438.13 | 9.83221 | Four stacks at the same peak, 60 ports each |

See also [#436](https://github.com/inferphysics/lamport/pull/436) for
unequal ports. Here only the input table reaches the irregular suffix.
The $10.93 difference from #442 includes geometry, port count, via and
link assumptions. It is too small to withstand several of the stresses
above. Nothing here establishes a global minimum or a hardware measurement.
