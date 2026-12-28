"""Draw the paired post-text and output-rate ratios from the fixed archive."""

from __future__ import annotations

from html import escape
from pathlib import Path

from stream_windows import audit, compare, read

HERE = Path(__file__).resolve().parent
INK = "#172b37"
SUB = "#526674"
TEAL = "#007064"
ORANGE = "#ae4319"
BLUE = "#3358a1"


def render(pairs):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="508" '
        'viewBox="0 0 1050 508" role="img" aria-labelledby="title desc">',
        '<title id="title">The default catches up in per-stream speed</title>',
        '<desc id="desc">Four paired trials. At 50% and 75% sharing the capped plan '
        "has about 52% as many streams after first text as the default. The speed "
        "ratio drops in all four pairs, so the throughput ratio falls too.</desc>",
        '<rect width="1050" height="508" rx="12" fill="#f9faf8"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#172b37">',
    ]

    def text(x, y, label, size=16, color=INK, weight=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(label)}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        out.append(
            f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="{color}" stroke-width="{width}"/>'
        )

    text(36, 38, "16 CLIENTS     /     CAPPED PLAN DIVIDED BY DEFAULT", 14, TEAL, 700)
    text(36, 78, "The stream count ratio holds steady as the speed advantage shrinks", 26, INK, 700)
    text(
        36,
        110,
        "Each line follows two launches. Open circles mark 50% shared input. "
        "Filled circles mark 75%.",
        17,
        SUB,
    )
    panels = [
        ("stream_ratio", "Streams after first text", "Mean number in flight", TEAL),
        ("per_stream_speed_ratio", "Speed per stream", "Inverse mean TPOT", BLUE),
        ("rate_ratio", "Output rate", "Tokens per second", ORANGE),
    ]
    chosen = [p for p in pairs if p["order"] != "DD" and p["shared"] >= 1984]
    for i, (key, heading, sub, color) in enumerate(panels):
        center = 192 + i * 332
        lo = [p[key] for p in chosen if p["shared"] == 1984]
        hi = [p[key] for p in chosen if p["shared"] == 2976]
        text(center, 161, heading, 20, color, 700, "middle")
        text(center, 186, sub, 16, SUB, 400, "middle")
        left, right = center - 82, center + 82
        low = (0.30, 1.20, 0.50)[i]
        for j, y in enumerate((207, 280, 353)):
            line(left - 27, y, right + 27, y, "#d7deda")
            text(left - 32, y + 5, f"{low + 0.4 - 0.2 * j:.1f}", 14, SUB, 400, "end")
        # All panels span 0.40 ratio units. Show ranges rather than
        # multiplying medians, which do not obey the pair identity.
        for x, vals in ((left, lo), (right, hi)):
            text(x, 385, "50%" if x == left else "75%", 16, SUB, 400, "middle")
            text(x, 410, f"{min(vals):.3f}\N{EN DASH}{max(vals):.3f}", 18, color, 700, "middle")
        for a, b in zip(lo, hi, strict=True):
            y1, y2 = [round(353 - (v - low) * 365, 2) for v in (a, b)]
            line(left, y1, right, y2, color, 2)
            for x, y, c in [(left, y1, "white"), (right, y2, color)]:
                out.append(
                    f'<circle cx="{x}" cy="{y}" r="4.3" fill="{c}" '
                    f'stroke="{color}" stroke-width="2"/>'
                )
        if i < 2:
            text(
                center + 166,
                291,
                "\N{MULTIPLICATION SIGN}" if i == 0 else "=",
                30,
                SUB,
                400,
                "middle",
            )
    line(36, 435, 1014, 435, "#d1dbd7")
    text(
        36,
        463,
        "Within a pair, the first two ratios multiply to the third. "
        "Numbers below each panel span the four pairs.",
        16,
        INK,
    )
    text(
        36,
        487,
        "The paired lines nearly coincide on the left. Rates use whole phases. "
        "The stream counts come from HTTP timestamps.",
        15,
        SUB,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    data = read(HERE / "observations.jsonl")
    with (HERE / "stream_windows.svg").open("w", encoding="utf8", newline="\n") as f:
        f.write(render(list(compare(audit(data)))))
