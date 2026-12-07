"""Shorter versions of the Milestone 3 comparison grids for the two-column final report.

Keeps the header and the selected rows of each grid and writes them to outputs/final/figures/.

    python scripts/final/03_report_figures.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/milestone3/figures"
OUT = ROOT / "outputs/final/figures"

ROWS = {
    "guidance_grid": [1, 3],
    "embedding_grid": [1, 4],
}


def row_bounds(img: Image.Image) -> tuple[int, list[tuple[int, int]]]:
    """End of the header and (top, bottom) of every image row, from the white gaps between rows."""
    a = np.asarray(img.convert("L"))
    white = (a > 245).mean(axis=1) > 0.97
    gaps, start = [], None
    for y, w in enumerate(np.append(white, True)):
        if w and start is None:
            start = y
        elif not w and start is not None:
            if y - start > 3:
                gaps.append((start, y))
            start = None
    gaps = [g for g in gaps if g[0] > 0]
    header_end = gaps[1][1] if len(gaps) > 1 else gaps[0][1]
    edges = [header_end] + [g[0] + (g[1] - g[0]) // 2 for g in gaps[2:]] + [a.shape[0]]
    return header_end, list(zip(edges[:-1], edges[1:]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, keep in ROWS.items():
        img = Image.open(SRC / f"{name}.png").convert("RGB")
        header_end, rows = row_bounds(img)
        parts = [img.crop((0, 0, img.width, header_end))]
        parts += [img.crop((0, rows[i][0], img.width, rows[i][1])) for i in keep]
        out = Image.new("RGB", (img.width, sum(p.height for p in parts)), "white")
        y = 0
        for p in parts:
            out.paste(p, (0, y))
            y += p.height
        out.save(OUT / f"{name}_short.png")
        print(name, f"{len(rows)} rows ->", keep, out.size)


if __name__ == "__main__":
    main()
