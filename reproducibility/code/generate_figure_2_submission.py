#!/usr/bin/env python3
"""Regenerate Atlas manuscript Figure 2 with a compact panel-B annotation layout.

The numerical values and visual encoding are unchanged from the earlier figure layout.
Only the placement/line breaks of the panel-B annotations are adjusted so the
"Permutation median" label stays fully inside the plotting area.

Usage
-----
python generate_figure_2_submission.py \
  --source-data Figure_2_repeated_identification_source_data.csv \
  --output-dir output
"""

from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

INK = "#1A1A1A"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GRID = "#D9D9D9"
FONT_NAME = "Arial"

REQUIRED_COLUMNS = {
    "Panel",
    "Measure",
    "Value",
    "Central 95% interval, lower limit",
    "Central 95% interval, upper limit",
    "Unit",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def select_font() -> str:
    for candidate in ("Arial", "Arimo", "Liberation Sans", "Nimbus Sans"):
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=candidate, weight="normal"),
                fallback_to_default=False,
            )
            font_manager.findfont(
                font_manager.FontProperties(family=candidate, weight="bold"),
                fallback_to_default=False,
            )
        except ValueError:
            continue
        return candidate
    raise RuntimeError(
        "Install Arial, Arimo, Liberation Sans, or Nimbus Sans before running this script."
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        require(not missing, f"Missing source-data columns: {sorted(missing)}")
        rows = list(reader)
    require(rows, "The source-data CSV is empty.")
    return rows


def value(row: dict[str, str], column: str) -> float:
    raw = row.get(column, "").strip()
    require(raw != "", f"Missing value in column {column!r}.")
    return float(raw)


def box_axes(axis) -> None:
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(0.8)


def add_panel_label(axis, label: str, *, x: float = -0.14, y: float = 1.12) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        clip_on=False,
    )


def save_outputs(figure, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "Figure_2.pdf"
    tiff_path = output_dir / "Figure_2.tif"
    preview_path = output_dir / "Figure_2_preview.png"
    creator = f"Matplotlib {matplotlib.__version__}"

    figure.savefig(
        pdf_path,
        format="pdf",
        facecolor="white",
        metadata={"Title": "Repeated candidate identification", "Creator": creator},
    )

    raster = BytesIO()
    figure.savefig(raster, format="png", dpi=600, facecolor="white")
    raster.seek(0)
    with Image.open(raster) as image:
        rgb = image.convert("RGB")
        rgb.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
        preview = rgb.copy()
        preview.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        preview.save(preview_path, format="PNG", optimize=True)

    plt.close(figure)

    with Image.open(tiff_path) as image:
        require(image.size == (4200, 2550), f"Unexpected TIFF size: {image.size}")
        require(image.mode == "RGB", f"TIFF must be RGB; found {image.mode}")
        require(image.tag_v2.get(259) == 5, "TIFF is not LZW-compressed.")
        dpi = image.info.get("dpi", (0, 0))
        require(all(abs(float(x) - 600) < 1 for x in dpi), f"Unexpected TIFF dpi: {dpi}")


def generate(source_data: Path, output_dir: Path) -> None:
    global FONT_NAME
    FONT_NAME = select_font()
    plt.rcParams.update(
        {
            "font.family": FONT_NAME,
            "font.sans-serif": [FONT_NAME],
            "font.size": 9.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )

    rows = read_rows(source_data)
    by_measure = {row["Measure"]: row for row in rows}
    expected_measures = {
        "Identified in one independent screen",
        "Identified in at least two independent screens",
        "Candidates identified repeatedly",
        "Permutation median and central 95% interval",
    }
    require(set(by_measure) == expected_measures, "Unexpected Figure 2 source-data measures.")

    counts = [
        int(value(by_measure["Identified in one independent screen"], "Value")),
        int(value(by_measure["Identified in at least two independent screens"], "Value")),
    ]
    interval = by_measure["Permutation median and central 95% interval"]
    observed = value(by_measure["Candidates identified repeatedly"], "Value") * 100
    median = value(interval, "Value") * 100
    lower = value(interval, "Central 95% interval, lower limit") * 100
    upper = value(interval, "Central 95% interval, upper limit") * 100

    require(counts == [441, 171] and sum(counts) == 612, f"Unexpected counts: {counts}")
    expected = np.array(
        [27.941176470588236, 21.47239263803681, 19.148936170212767, 23.809523809523807]
    )
    require(
        np.allclose(np.array([observed, median, lower, upper]), expected, rtol=0, atol=1e-12),
        "The Figure 2 permutation values differ from the reported values.",
    )

    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.0, 4.25),
        gridspec_kw={"width_ratios": [1.02, 1.0]},
        facecolor="white",
    )

    x = np.arange(2)
    labels = ["Identified in one\ndisease screen", "Identified in at least\ntwo disease screens"]
    bars = left.bar(x, counts, color=[BLUE, ORANGE], edgecolor="white", linewidth=0.8, width=0.62)
    left.set_xticks(x, labels)
    left.set_ylim(0, 525)
    left.set_yticks([0, 200, 400])
    left.set_ylabel("Candidate accessions or lines (n)", labelpad=2)
    left.set_title("Candidates identified in one or more screens", loc="left", pad=5, fontweight="bold")
    add_panel_label(left, "A")
    for bar, count in zip(bars, counts, strict=True):
        left.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 14,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    box_axes(left)
    left.grid(axis="y", color=GRID, linewidth=0.6)
    left.set_axisbelow(True)

    # Panel B: retain the reported values and encoding, but keep all annotations fully
    # inside the plotting box. Shorter line breaks prevent the median label from
    # protruding across the left border.
    right.hlines(0, lower, upper, color=BLUE, linewidth=8, alpha=0.34, zorder=2)
    right.scatter([median], [0], marker="D", s=38, color=BLUE, edgecolor=INK, linewidth=0.55, zorder=3)
    right.scatter([observed], [0], marker="o", s=110, color=ORANGE, edgecolor=INK, linewidth=0.65, zorder=4)

    right.text(
        median,
        0.205,
        f"Permutation\nmedian {median:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.7,
    )
    right.text(
        observed,
        0.205,
        f"Observed\n{observed:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
    right.text(
        (lower + upper) / 2,
        -0.285,
        f"Central 95% interval\n{lower:.1f} to {upper:.1f}%",
        ha="center",
        va="top",
        fontsize=8.7,
    )

    right.set_xlim(15, 32)
    right.set_xticks([15, 20, 25, 30])
    right.set_ylim(-0.72, 0.68)
    right.set_yticks([])
    right.set_xlabel("Candidates identified repeatedly (%)", labelpad=2)
    right.set_title("Observed proportion exceeded\nthe permutation interval", loc="left", pad=5, fontweight="bold")
    add_panel_label(right, "B")
    box_axes(right)
    right.grid(axis="x", color=GRID, linewidth=0.6)
    right.set_axisbelow(True)

    figure.subplots_adjust(left=0.11, right=0.985, bottom=0.22, top=0.84, wspace=0.42)
    save_outputs(figure, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the corrected Atlas manuscript Figure 2.")
    parser.add_argument("--source-data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate(args.source_data.expanduser().resolve(), args.output_dir.expanduser().resolve())
    print(f"Generated corrected Figure 2 in {args.output_dir.expanduser().resolve()}")


if __name__ == "__main__":
    main()
