"""Plot the registered secondary outcome from the four D/P pairs and the DD control."""

from __future__ import annotations

from statistics import median

from capture import ORDER, ROOT
from diagnostics import diagnostics
from replay import lines
from serve_local import require


def ratios(rows, shared):
    paired = []
    null = None
    for i, order in enumerate(ORDER):
        first, second = sorted(
            (r for r in rows if r["block"] == i and r["shared"] == shared),
            key=lambda r: r["position"],
        )
        require(first["arm"] + second["arm"] == order, "wrong order")
        r = second["rate"] / first["rate"]
        if order == "DD":
            null = r
        else:
            paired.append(1 / r if order == "PD" else r)
    return min(paired), median(paired), max(paired), null


def figure(rows):
    ink, teal, amber, grey = "#102a43", "#005f75", "#994700", "#485c6d"
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="426" viewBox="0 0 920 426">',
        "<title>Output rate ratios at 16 clients by shared prompt fraction</title>",
        "<desc>Circles and whiskers show the median and range of four paired ratios. "
        "Diamonds show the second default divided by the first default.</desc>",
        '<rect width="920" height="426" fill="#f9fbfd"/>',
        '<g font-family="Segoe UI, Helvetica, Arial, sans-serif">',
    ]

    def label(x, y, s, size=17, col=ink, w=400, anchor="start"):
        body.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" '
            f'fill="{col}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x1, y1, x2, y2, c, w=1):
        body.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')

    def dot(x, y):
        body.append(
            f'<circle cx="{x}" cy="{y}" r="7.5" fill="{teal}" stroke="white" stroke-width="1.5"/>'
        )

    def diamond(x, y):
        body.append(
            f'<path d="M{x} {y - 6} l6 6 -6 6 -6 -6 z" fill="white" '
            f'stroke="{amber}" stroke-width="2.4"/>'
        )

    def scale(r):
        require(0.6 <= r <= 1.1, "adjust axis to include all observations")
        return round(180 + (r - 0.6) * 1010, 2)

    label(28, 39, "Throughput at 16 clients", 27, ink, 700)
    line(30, 71, 65, 71, teal, 3)
    dot(47, 71)
    label(76, 77, "Cap / default   (median and range of four pairs)", 16, teal, 600)
    diamond(515, 71)
    label(533, 77, "Default / default   (one restart pair)", 16, amber, 600)
    label(28, 117, "Shared input", 16, grey, 600)
    label(805, 117, "Median", 16, grey, 600, "end")
    label(892, 117, "Restart", 16, grey, 600, "end")
    for x in range(60, 111, 10):
        p = scale(x / 100)
        line(p, 133, p, 351, "#9bafbc" if x == 100 else "#d6e1e8", 2 if x == 100 else 1)
        label(p, 118, f"{x}%", 16, grey, 600 if x == 100 else 400, "middle")
    for j in range(4):
        lo, med, hi, dd = ratios(rows, j * 992)
        y = 151 + j * 57
        label(28, y + 11, f"{25 * j}%", 21, ink, 600)
        line(scale(lo), y, scale(hi), y, teal, 4)
        for r in (lo, hi):
            line(scale(r), y - 5, scale(r), y + 5, teal, 2)
        dot(scale(med), y)
        diamond(scale(dd), y + 17)
        label(805, y + 11, f"{med:.1%}", 19, teal, 700, "end")
        label(892, y + 11, f"{dd:.1%}", 17, amber, 600, "end")
    line(28, 365, 892, 365, "#cbd9e3")
    label(
        28,
        390,
        "100% means equal output rates. Whiskers show the observed range across four pairs.",
        16,
        grey,
    )
    label(
        28,
        412,
        "8-sequence cap. Each level has 64 requests with 3,968 input and 128 output tokens.",
        16,
        grey,
    )
    return "\n".join([*body, "</g>", "</svg>", ""])


if __name__ == "__main__":
    chart = figure(diagnostics(lines(ROOT / "observations.jsonl")))
    (ROOT / "throughput.svg").write_text(chart, encoding="utf8", newline="\n")
