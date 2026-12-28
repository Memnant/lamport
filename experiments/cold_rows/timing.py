"""Replay the 4-KiB transfers in layout.py. A conditional check outside the scorer.

There are 21 ticks per ns, hence 20 ticks per 1.05 GHz cycle. Each active 32x64
panel streams one 64x64 FP8 weight page in 64 cycles. For every batch of panels,
wait for the last page. A port cannot reuse its FIFO slot until its previous
consumer releases it. Nothing in this script changes the machine or price file.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from layout import (
    BATCH,
    DEPTH,
    H0,
    HEAD,
    KV,
    LAYERS,
    M0,
    META,
    NORM,
    OPS,
    PAGE,
    PORTS,
    SCALES,
    W0,
    WEIGHTS,
)

NS, CLOCK = 21, 20
PANELS = 3 * 18
LINK = 12 * 12.6
STEP = 64 * CLOCK
ROUTE = 5 + 2  # rotate 19 ports within each band, then correct one surplus lane
HOP = 200 * NS
CPU = (500_000 + 5000 * BATCH) * NS
HIDDEN = BATCH * 8192 * 2


def panel(first: int, width: int, offset: int) -> int:
    """Offline order for a K step. Keep each output on the same accumulator.

    A width of 3d+r needs d panels in each band and one more in bands
    [0,r). Each source band gets d or d+1 pages. When the two sets of
    extras differ, move the one surplus page to the one missing lane.
    """
    band = (first + offset) % 3
    destination = 3 * (offset // 3) + band
    if destination < width:
        return destination
    r = width % 3
    missing = next(b for b in range(r) if (b - first) % 3 >= r)
    return width - r + missing


def cycles(ticks: int) -> int:
    return ((ticks + CLOCK - 1) // CLOCK) * CLOCK


def reduce_time(size: int) -> int:
    return 6 * (HOP + ceil(NS * (size // 4) / LINK))


def arithmetic(flops: int, efficiency: float) -> int:
    return ceil(flops / (PANELS * 32 * 64 * 2 * efficiency)) * CLOCK


@dataclass(frozen=True)
class Timing:
    slots: int = 4
    rate: int = 64  # GB/s when transmitting
    gap: int = 100  # ns for each 13- or 14-pair group touched
    tiled: bool = True
    cap_compute: bool = False
    kv_read: int = 4000  # GB/s while consuming KV from the staging area
    attention_eff: float = 0.60

    @property
    def transfer(self) -> int:
        return ceil(NS * PAGE / self.rate)

    def small(self, pages: int) -> int:
        """Each short metadata or update pass uses at most one page per port."""
        assert 0 < pages <= PORTS
        return self.gap * NS + self.transfer

    def projection(self, start: int, k: int, n: int, reduce: bool) -> int:
        """Stage time. Inputs are a page offset and K,N in units of 64."""
        bus = [0] * PORTS
        free = [[0] * PORTS for _ in range(self.slots)]
        array = ring = 0
        cursor = start
        gap, transfer = self.gap * NS, self.transfer
        tiles = ceil(n / PANELS)
        for tile in range(tiles):
            width = (n + tile) // tiles
            begin = array
            for _ in range(k):
                # Consecutive pages rotate across the three bands. Each
                # band takes at most 18 consecutive (cyclic) ports of 19.
                # Pages are stored in panel() order, with a pipelined route.
                ready = array
                for page in range(cursor, cursor + width):
                    index, port = divmod(page, PORTS)
                    opening = page < start + PORTS or index % DEPTH in (0, 14)
                    slot = free[index % self.slots]
                    bus[port] = max(bus[port], slot[port]) + transfer + gap * opening
                    ready = max(ready, bus[port])
                array = cycles(ready) + STEP
                for page in range(cursor, cursor + width):
                    index, port = divmod(page, PORTS)
                    free[index % self.slots][port] = array
                cursor += width
            # Pipelined routing, then systolic fill/drain. The optional
            # stricter test limits dense FLOPS separately on every tile.
            array += (ROUTE + 31 + 63) * CLOCK
            if self.cap_compute:
                array = max(array, begin + arithmetic(2 * BATCH * k * width * PAGE, 0.7))
            if reduce and self.tiled:
                ring = max(array, ring) + reduce_time(width * PAGE)
        assert cursor == start + n * k
        if reduce and not self.tiled:
            ring = array + reduce_time(n * PAGE)
        return max(array, ring)

    def attention(self, first: int) -> int:
        """Two alternating 2 MiB chunks. Charge one opening for every group touched."""
        chunk = 512
        consume = max(
            arithmetic(chunk * PAGE * 16, self.attention_eff),
            cycles(ceil(chunk * PAGE * NS / self.kv_read)),
        )
        bus = [0] * PORTS
        free = [0, 0]
        done = 0
        for i, lo in enumerate(range(first, first + KV, chunk)):
            for port in range(PORTS):
                a = (lo + PORTS - 1 - port) // PORTS
                b = (lo + chunk + PORTS - 1 - port) // PORTS
                opens = int(i == 0)
                for edge in (0, 14):
                    opens += (b - 1 - edge) // DEPTH - (a - 1 - edge) // DEPTH
                if i == 0 and a % DEPTH in (0, 14):
                    opens -= 1
                bus[port] = (
                    max(bus[port], free[i % 2]) + (b - a) * self.transfer + opens * self.gap * NS
                )
            done = cycles(max(done, *bus)) + consume
            free[i % 2] = done
        return done

    def ms(self) -> float:
        """Serial phases. Keep the stock compute and collective floor in each layer."""
        # All 32 input lookups on one port, each two pages plus a scale page.
        total = CPU + 3 * BATCH * self.small(1) + reduce_time(HIDDEN)
        period = PORTS * DEPTH
        floor = arithmetic(2 * BATCH * WEIGHTS * PAGE, 0.7) + arithmetic(16 * KV * PAGE, 0.6)
        for layer in range(LAYERS):
            start = W0 + layer * WEIGHTS
            work = self.attention(layer * KV)
            for op, (k, n) in enumerate(OPS):
                work += self.projection(start % period, k, n, op in (1, 3))
                start += k * n
            total += max(work, floor + 2 * reduce_time(HIDDEN)) + 5000 * NS
            # Two independent heads, 32 pages each. Read, then write back.
            total += self.small(META) + 4 * self.small(BATCH)
        assert start == H0
        total += self.small(SCALES + NORM)
        total += max(
            self.projection(H0 % period, *HEAD, False),
            arithmetic(2 * BATCH * (M0 - H0) * PAGE, 0.7),
        )
        # Full BF16 gather in three hops even if the endpoint can stream it.
        total += 3 * (HOP + ceil(NS * HEAD[1] * PAGE / LINK))
        return total / (NS * 1e6)


if __name__ == "__main__":
    for trial in (
        Timing(),
        Timing(slots=3),
        Timing(slots=2),
        Timing(gap=150),
        Timing(tiled=False),
        Timing(cap_compute=True),
        Timing(rate=56, gap=0),
        Timing(rate=56),
        Timing(rate=40, kv_read=3000),
        Timing(attention_eff=0.15),
    ):
        print(trial, f"{trial.ms():.5f} ms", flush=True)
