"""Render the paired comparison and the actual pen lifts on the clock example."""

import json
from pathlib import Path

import numpy as np

from penshap.stability import bisect_path

BLUE = "#294fe0"
INK = "#202332"
GRAY = "#565c70"


def figure():
    report = json.loads(Path("results/penlift.json").read_text())
    examples = json.loads(Path("docs/examples.json").read_text())
    clock = next(e for e in examples if e["label"] == "clock")
    paths = [np.array(p, dtype=float) for p in clock["paths"]]
    joints = [parts[1][0] for p in paths if len(parts := bisect_path(p)) == 2]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 386" role="img" aria-labelledby="title desc">',
        '<title id="title">What changes when the model trains with extra pen lifts?</title>',
        f'<desc id="desc">Accuracy gain over the matched control with 95% paired bootstrap intervals. Clock based on Google Quick, Draw! sketch {clock["id"]}, CC BY 4.0. Rings mark added pen lifts.</desc>',
        '<rect width="1120" height="386" fill="#f8f8f4" rx="18"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        '<rect x="17" y="17" width="280" height="352" rx="15" fill="white" stroke="#deded8"/>',
    ]

    def text(x, y, label, size=18, color=INK, anchor="start", weight=400):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{label}</text>'
        )

    text(157, 57, "Same clock, more lifts", 21, anchor="middle", weight=700)
    out.append(
        f'<g transform="translate(59 84) scale(.77)" fill="none" stroke="{BLUE}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">'
    )
    for path in paths:
        points = "L".join(f"{x:g} {y:g}" for x, y in path)
        if len(path) == 1:
            points += "l.01 .01"
        out.append(f'<path d="M{points}"/>')
    for x, y in joints:
        out.append(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="6.5" stroke="#e45728" stroke-width="4" fill="white"/>'
        )
    out.append("</g>")
    text(
        157,
        317,
        f"{len(paths)} strokes → {len(paths) + len(joints)} strokes",
        19,
        anchor="middle",
        weight=600,
    )
    text(157, 343, "Rings mark new pen lifts", 16, GRAY, "middle")
    text(338, 58, "Accuracy gain over matched control", 26, weight=700)
    text(
        338,
        89,
        f"{report['unseen']:,} new drawings   ·   Percentage points with 95% paired intervals",
        18,
        GRAY,
    )

    def project(points):
        return 585 + 41 * points

    for tick in (0, 2, 4, 6, 8, 10):
        x = project(tick)
        color = "#9497a7" if tick == 0 else "#dedfdc"
        out.append(f'<path d="M{x} 117V311" stroke="{color}" stroke-width="1.5"/>')
        text(x, 344, "+" + str(tick) if tick else "0", 17, GRAY, "middle")
    for i, (mode, label) in enumerate(
        [
            ("original", "Original drawing"),
            ("reverse", "Reverse paths"),
            ("longest", "Split longest stroke"),
            ("all", "Split each stroke"),
        ]
    ):
        y = 139 + i * 50
        effect = report["conditions"][mode]["adapted_minus_control"]
        lo, hi = [project(100 * v) for v in effect["ci95"]]
        mid = project(100 * effect["mean"])
        color = BLUE if lo > project(0) else GRAY
        text(338, y + 6, label, 18, INK, weight=600 if mode == "all" else 400)
        out.append(
            f'<path d="M{lo:.3f} {y}H{hi:.3f} M{lo:.3f} {y - 7}v14 M{hi:.3f} {y - 7}v14" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        out.append(f'<circle cx="{mid:.3f}" cy="{y}" r="5.5" fill="{color}"/>')
        text(
            1081,
            y + 6,
            f"{100 * effect['mean']:+.2f}".replace("-", "−"),
            19,
            color,
            "end",
            700,
        )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    Path("results/penlift.svg").write_text(figure())
