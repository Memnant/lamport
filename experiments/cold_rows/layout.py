"""Challenge 8: give the extra bank pairs to the input embedding.

Run from the repository root with python experiments/cold_rows/layout.py.
All indices are zero based. The first 27 pairs per port cover all traffic
except a suffix of the input table. Dimensions below are for one TP4 rank.
"""

from __future__ import annotations

import argparse
from math import ceil, floor, pi, sqrt
from typing import NamedTuple

PAGE = 4096
PORTS = 3 * 19
DEPTH = 27
ROWS = 1280 * 19 // 20
PLANES = 3
PAIRS = 3 * 43 * 12
BATCH, LAYERS, WIDTH = 32, 80, 8192
KV = BATCH * 4096 * 2 * 2 * 128 // PAGE
# K, N in units of 64. Read each scale vector once. Two K/V scale values
# are packed next to the QKV scales. Keep the RMSNorms in BF16.
OPS = ((128, 40), (32, 128), (128, 224), (112, 128))
HEAD = (128, 128256 // 4 // 64)
WEIGHTS = sum(k * n for k, n in OPS)
NORM = WIDTH * 2 // PAGE
META = 2 * NORM + sum(
    ceil((64 * n + (2 if not i else 0)) * 4 / PAGE) for i, (_, n) in enumerate(OPS)
)
VOC = HEAD[0] * HEAD[1]
SCALES = ceil(64 * HEAD[1] * 4 / PAGE)
# KV, projections, head, metadata, final RMSNorm and head scales.
# Keep room for one new column before the input scales and embedding.
W0 = LAYERS * KV
H0 = W0 + LAYERS * WEIGHTS
M0 = H0 + VOC
TAIL = M0 + LAYERS * META + NORM + SCALES
COLD = TAIL + LAYERS * BATCH
END = COLD + SCALES + VOC
COMMON = PORTS * DEPTH * PLANES * ROWS
LIMIT = PAIRS * PLANES * ROWS
SIDE = 3 * ceil(86 * 124 / 3)  # um, round the bank span to a hybrid bond pitch


def boundary(port: int) -> int:
    """First pair in the 43-column x 12-row band, counted by column."""
    return port * 43 * 12 // 19


LONG = tuple(
    b * 3 + stripe
    for b in range(19)
    if boundary(b + 1) - boundary(b) > DEPTH
    for stripe in range(3)
)


class Slot(NamedTuple):
    channel: int
    plane: int
    row: int
    pair: int


def locate(page: int) -> Slot:
    if not 0 <= page < LIMIT:
        raise IndexError(page)
    if page < COMMON:
        address, channel = divmod(page, PORTS)
        address, pair = divmod(address, DEPTH)
    else:
        address, port = divmod(page - COMMON, len(LONG))
        channel, pair = LONG[port], DEPTH
    row, plane = divmod(address, PLANES)
    return Slot(channel, plane, row, pair)


def number(s: Slot) -> int:
    if not (0 <= s.row < ROWS and 0 <= s.plane < PLANES and 0 <= s.channel < PORTS):
        raise IndexError(s)
    address = s.row * PLANES + s.plane
    if 0 <= s.pair < DEPTH:
        return (address * DEPTH + s.pair) * PORTS + s.channel
    if s.pair == DEPTH and s.channel in LONG:
        return COMMON + address * len(LONG) + LONG.index(s.channel)
    raise IndexError(s)


def bank(channel: int, pair: int, half: int) -> tuple[int, int, int]:
    """(band, bank column, bank row). Alternate sides before local grouping."""
    port, band = divmod(channel, 3)
    # Consecutive physical pairs alternate sides. Read the first 14
    # from one side, then the remaining 13 or 14 from the opposite side.
    relative = 2 * pair if pair < 14 else 2 * (pair - 14) + 1
    column, index = divmod(boundary(port) + relative, 12)
    return band, 2 * column + half, index // 2 + 6 * (index % 2)


def scan() -> int:
    """Exhaust the usable slots in both the full region and the suffix."""
    for page in range(LIMIT):
        if number(locate(page)) != page:
            raise ValueError(page)
    return LIMIT


def cost(area: float, *, dram: float = 5992, per_plane: bool = False) -> tuple[int, float]:
    """Independent card calculation for one monolithic logic die per stack."""
    pitch = sqrt(area) + 0.2
    sites = floor(pi * 145**2 / pitch**2 - pi * 290 / (sqrt(2) * pitch))
    logic_yield = (1 + area * 0.00009) ** -10
    memory_yield = 0.975 * (1 + area * 0.00008) ** -10
    good = logic_yield * memory_yield ** (PLANES if per_plane else 1) * 0.95**PLANES * 0.99
    stack = ((9500 + PLANES * (dram + 1000)) / sites + 10) / good
    return sites, 4 * (stack + 0.025253 * area)


def side_um(gain: float = 1.30, vias: int = 4096) -> int:
    """Same fixed bank width and corridor pitch. Round the height up."""
    height = ceil(36e6 * 2.5 / 2048 / gain / 124)
    half = height * 6  # six physical rows above/below each via field
    band = 2 * half + 6 * ceil(vias / 93)
    return max(SIDE, 3 * band)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="round-trip every usable page")
    args = parser.parse_args()
    print("base, extra, unused pages", COMMON, LIMIT - COMMON, LIMIT - END)
    print("extra pairs on channels", LONG)
    print("cold suffix pages", END - COMMON)
    print("hot counts per port (quotient, remainder)", divmod(TAIL, PORTS))
    print(
        "KV peak, putting KV last vs putting embedding last",
        ceil((KV - (END - COMMON)) / PORTS) + ceil((END - COMMON) / len(LONG)),
        ceil(KV / PORTS),
    )
    if args.all:
        print("page round trips", scan())
    minimum = 36 * 2.5 / 2048 / 1.30
    logic = 9.14 + 8 * 2**20 * 0.274 / 1e6 + 232.2432e12 * 318.84 / 1e15 + 20.08 + 13 * 0.63
    uniform = 2 * PORTS * 28 * minimum + PORTS * 4096 * 0.006**2
    for name, area in (
        ("base", max(logic, (SIDE / 1000) ** 2)),
        ("outer snap to 6 um", (6 * ceil(SIDE / 6) / 1000) ** 2),
        ("28 pairs, area bound", uniform),
        ("add two vector units", logic + 2 * 0.67),
        ("add vector, NoC, control", logic + 2 * (0.67 + 6.60 + 3.67)),
        ("1.25x density", (side_um(1.25) / 1000) ** 2),
        ("1.00x density", (side_um(1.0) / 1000) ** 2),
        ("dual vias", (side_um(vias=6912) / 1000) ** 2),
    ):
        sites, usd = cost(area)
        print(f"{name:24s} {area:.6f} mm2 {sites} sites USD {usd:.2f}")
    print(
        f"independent DRAM yields USD {cost(max(logic, (SIDE / 1000) ** 2), per_plane=True)[1]:.2f}"
    )


if __name__ == "__main__":
    main()
