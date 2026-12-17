"""Render the published measurements offline with Pillow."""

import json
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
INK, MUTED, GRID = "#10263B", "#455A70", "#D1DBE5"
BLUE, TEAL = "#164ECD", "#00796D"
FORMATS = {
    "4": ("4-bit", BLUE),
    "8": ("8-bit", TEAL),
    "k8v4": ("K8/V4", "#8050A5"),
    "k4v8": ("K4/V8", "#BC561D"),
    "bf16": ("BF16", "#536478"),
}


@cache
def font(size, bold):
    family = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / family
    fallback = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(path) if path.exists() else fallback, size)


class Chart:
    def __init__(self, title, subtitle, source):
        self.image = Image.new("RGB", (2000, 1150), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.label(72, 68, title, 68, bold=True)
        self.label(74, 150, subtitle, 40, MUTED)
        self.draw.line((72, 1044, 1928, 1044), GRID, 3)
        self.label(72, 1095, f"Source   results/{source}.json", 34, MUTED)
        self.label(1928, 1095, "mlx-flashkv   /   Apple M5 Pro", 34, MUTED, anchor="rm")

    def label(self, x, y, text, size, color=INK, *, anchor="lm", bold=False):
        self.draw.text((x, y), text, color, font(size, bold), anchor=anchor)

    def save(self, name):
        self.image.save(OUT / f"{name}.png")


def contexts(data, *, memory):
    rows = {(r["context"], r["format"]): r for r in data["summary"]}
    windows = sorted({n for n, _ in rows})
    capacity = data["runs"][0]["machine"]["memsize_gb"]
    if memory:
        title = "Only 4-bit KV avoided swapouts at 1M"
        subtitle = "Peak Metal allocation (GiB)   /   Model weights (~17 GB) share unified memory."
    else:
        title = "Recall fell with longer contexts in every format"
        subtitle = "Correct answers (%)   /   Synthetic facts in real documents, decimal output"
    chart = Chart(title, subtitle, "real_documents")
    for i, (name, color) in enumerate(FORMATS.values()):
        x = 145 + 300 * i
        chart.draw.rectangle((x, 214, x + 40, 254), color)
        chart.label(x + 56, 235, name, 40, bold=True)
    if memory:
        chart.label(1650, 235, "* Swapouts", 40, bold=True)

    def y(value):
        return 875 - value * 550 / (capacity if memory else 80)

    for tick in range(0, 41 if memory else 81, 10 if memory else 20):
        chart.draw.line((130, y(tick), 1930, y(tick)), GRID, 3)
        chart.label(105, y(tick), str(tick), 35, MUTED, anchor="rm")
    if memory:
        chart.draw.line((130, y(capacity), 1930, y(capacity)), INK, 4)
        chart.label(1930, 298, f"{capacity:g} GB unified memory", 34, INK, anchor="rm", bold=True)

    for i, n in enumerate(windows):
        group = [rows[n, key] for key in FORMATS if (n, key) in rows]
        center = 355 + i * 450
        for j, row in enumerate(group):
            x = center + (j - (len(group) - 1) / 2) * 86
            value = row["peak_metal_gib"] if memory else 100 * row["decimal"]["all"]["mean"]
            color = FORMATS[row["format"]][1]
            chart.draw.rectangle((x - 36, y(value), x + 36, 875), color)
            chart.label(x, y(value) - 28, f"{value:.1f}", 34, INK, anchor="mm", bold=True)
            if memory and row["swapouts"]:
                chart.label(x, y(value) + 50, "*", 70, "white", anchor="mm", bold=True)
        window = f"{n // 1024}K" if n < 2**20 else "1M"
        chart.label(center, 926, window, 46, INK, anchor="mm", bold=True)
    seeds = [len(rows[n, "4"]["seeds"]) for n in windows]
    note = (
        "BF16 exceeded capacity at 1M."
        if memory
        else (f"{seeds[0]} seeds through 512K, {seeds[-1]} at 1M. BF16 omitted at 1M.")
    )
    chart.label(1030, 999, "Context window (tokens)   /   " + note, 36, MUTED, anchor="mm")
    chart.save("memory_vs_context" if memory else "recall_vs_context")


def breakdown(profile):
    shares = profile["percent"]
    groups = {
        "Global attention": ["global"],
        "Mixture of experts": [k for k in shares if k.startswith("moe_")],
        "Residuals and norms": ["residual"],
        "Attention projections": ["projections"],
        "Sliding attention": ["sliding"],
    }
    groups["Other"] = sorted(shares.keys() - set().union(*groups.values()))
    duration = profile["timing"]["prefill_s"]
    chart = Chart(
        "Global attention took over a third of prefill",
        f"1M context   /   Synchronized profile, seed {profile['seed']}   /   {duration:,.2f} s",
        "real_prefill",
    )
    chart.label(600, 253, "Share of profiled prefill time (%)", 38, MUTED)
    for i, (name, keys) in enumerate(groups.items()):
        value = sum(shares[k] for k in keys)
        y = 348 + i * 115
        chart.label(72, y, name, 44, bold=True)
        chart.draw.rectangle((600, y - 32, 600 + 30 * value, y + 32), BLUE if not i else TEAL)
        chart.label(630 + 30 * value, y, f"{value:.2f}%", 44, bold=True)
    chart.save("prefill_breakdown_1m")


def main():
    OUT.mkdir(exist_ok=True)
    data = json.loads((ROOT / "results/real_documents.json").read_bytes())
    contexts(data, memory=True)
    contexts(data, memory=False)
    breakdown(json.loads((ROOT / "results/real_prefill.json").read_bytes())["profile"])


if __name__ == "__main__":
    main()
