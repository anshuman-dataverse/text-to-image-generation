"""Gallery figures and the gallery page from outputs/final/gallery/.

- outputs/final/figures/gallery_showcase.png: the best multi-object images of SD v1.5 and SD v2.1-base
- outputs/final/figures/gallery_guidance.png, gallery_embedding.png, gallery_models.png: the same
  caption and seed under each setting
- outputs/final/figures/gallery_failures.png: real photo against SD v1.5 for the failure cases
- docs/final/Gallery.md: every gallery image with its caption, CLIP score and missed objects

    python scripts/final/04_gallery_figures.py
"""
import csv
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
GAL = ROOT / "outputs/final/gallery"
FIG = ROOT / "outputs/final/figures"
PAGE = ROOT / "docs/final/Gallery.md"
GREEN, RED = "#2E7D32", "#C62828"

LABELS = {
    "sd15_w1": "w = 1", "sd15_w2": "w = 2", "sd15_w3": "w = 3", "sd15_w5": "w = 5",
    "sd15_w7.5": "SD v1.5", "sd15_w10": "w = 10",
    "sd15_emb_clip_penultimate": "CLIP penultimate", "sd15_emb_clip_pooled": "CLIP sentence vector",
    "sd15_emb_bert_raw": "BERT, no adapter", "sd15_emb_bert_adapter": "BERT + adapter",
    "sd14_w7.5": "SD v1.4", "sd21_w7.5": "SD v2.1-base", "real": "real photo",
}
SECTION_LABEL = {"guidance": {"sd15_w7.5": "w = 7.5"}, "embedding": {"sd15_w7.5": "CLIP last layer"}}


def img(set_name: str, idx: int, size: int = 384):
    return Image.open(GAL / set_name / f"{idx:04d}.jpg").convert("RGB").resize((size, size), Image.LANCZOS)


def objects_line(r: dict) -> tuple[str, str]:
    found = [o for o in r["found"].split(";") if o]
    missed = [o for o in r["missed"].split(";") if o]
    return ("  ".join("✓ " + o for o in found), "  ".join("✗ " + o for o in missed))


def annotate(ax, r: dict, head: str, width: int = 30):
    ax.set_title(head + f"\nCLIP {float(r['clip_score']):.1f}", fontsize=7.5, loc="left")
    marks(ax, r, 6.5, 0.09)


def marks(ax, r: dict, size: float, step: float):
    y = -0.04
    for text, color in zip(objects_line(r), (GREEN, RED)):
        if text:
            ax.text(0.0, y, text, color=color, fontsize=size, transform=ax.transAxes, va="top")
            y -= step


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def showcase(rows: list[dict]):
    cols = 6
    n = len(rows)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(cols * 2.1, 2.75 * ((n + cols - 1) // cols)))
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, r in zip(axes.flat, rows):
        ax.imshow(img(r["set"], int(r["idx"])))
        ax.set_title(textwrap.fill(r["caption"], 30), fontsize=6.3, loc="left")
        ax.text(0.0, -0.04, f"{LABELS[r['set']]} · CLIP {float(r['clip_score']):.1f}", fontsize=6.5,
                transform=ax.transAxes, va="top", color="#444444")
    fig.subplots_adjust(wspace=0.06, hspace=0.42)
    save(fig, "gallery_showcase.png")


def comparison(section: str, rows: list[dict], with_real: bool, fname: str):
    sets = list(dict.fromkeys(r["set"] for r in rows))
    idxs = list(dict.fromkeys(int(r["idx"]) for r in rows))
    by = {(r["set"], int(r["idx"])): r for r in rows}
    cols = sets + (["real"] if with_real else [])
    if with_real:
        cols = ["real"] + sets
    fig, axes = plt.subplots(len(idxs), len(cols) + 1, figsize=(1.9 * (len(cols) + 1), 2.35 * len(idxs)),
                             gridspec_kw={"width_ratios": [1.0] + [1.6] * len(cols)})
    for i, idx in enumerate(idxs):
        cap = by[(sets[0], idx)]["caption"]
        axes[i, 0].set_axis_off()
        axes[i, 0].text(1.0, 0.5, textwrap.fill(cap, 22), ha="right", va="center", fontsize=7,
                        transform=axes[i, 0].transAxes)
        for j, s in enumerate(cols):
            ax = axes[i, j + 1]
            ax.imshow(img(s, idx))
            ax.set_xticks([]); ax.set_yticks([])
            if s == "real":
                ax.set_title("real photo", fontsize=7.5, loc="left")
            else:
                annotate(ax, by[(s, idx)], SECTION_LABEL.get(section, {}).get(s, LABELS[s]))
    fig.subplots_adjust(wspace=0.08, hspace=0.55)
    save(fig, fname)


def failures(rows: list[dict]):
    fig, axes = plt.subplots(2, len(rows), figsize=(1.75 * len(rows), 4.0))
    for j, r in enumerate(rows):
        idx = int(r["idx"])
        axes[0, j].imshow(img("real", idx)); axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[0, j].set_title(textwrap.fill(r["caption"], 26), fontsize=6.2, loc="left")
        axes[1, j].imshow(img(r["set"], idx)); axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
        marks(axes[1, j], r, 6, 0.08)
    axes[0, 0].set_ylabel("real photo", fontsize=7.5)
    axes[1, 0].set_ylabel("SD v1.5", fontsize=7.5)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    save(fig, "gallery_failures.png")


def page(sections: dict):
    rel = "../../outputs/final/gallery"
    titles = {
        "showcase": "SD v1.5: multi-object captions with every object drawn",
        "showcase_sd21": "SD v2.1-base: multi-object captions with every object drawn",
        "guidance": "Guidance scale: same caption and seed",
        "embedding": "Text embedding: same caption and seed",
        "models": "Models: captions where SD v2.1-base draws an object that SD v1.5 misses",
        "failures": "Failure cases: SD v1.5 against the real photo",
    }
    lines = ["# Generated image gallery", "",
             "All images: 512×512, DPM-Solver++ 20 steps, caption *i* generated from seed *i*; "
             "w = 7.5 unless stated. ✓ objects the detector finds, ✗ objects it misses.", ""]
    for key, rows in sections.items():
        lines += [f"## {titles[key]}", ""]
        if key.startswith("showcase"):
            cells = [f'<img src="{rel}/{r["set"]}/{int(r["idx"]):04d}.jpg" width="240"><br>{r["caption"]}'
                     f"<br>CLIP {float(r['clip_score']):.1f}" for r in rows]
            lines += ["| | | |", "|---|---|---|"]
            lines += ["| " + " | ".join(cells[i:i + 3]) + " |" for i in range(0, len(cells), 3)]
            lines += [""]
            continue
        idxs = list(dict.fromkeys(int(r["idx"]) for r in rows))
        sets = list(dict.fromkeys(r["set"] for r in rows))
        by = {(r["set"], int(r["idx"])): r for r in rows}
        for idx in idxs:
            cap = by[(sets[0], idx)]["caption"]
            cols = (["real"] if key in ("models", "failures") else []) + sets
            heads = [SECTION_LABEL.get(key, {}).get(s, LABELS[s]) for s in cols]
            cells = []
            for s in cols:
                cell = f'<img src="{rel}/{s}/{idx:04d}.jpg" width="160">'
                if s != "real":
                    r = by[(s, idx)]
                    ok, miss = objects_line(r)
                    cell += f"<br>CLIP {float(r['clip_score']):.1f}" + (f"<br>{miss}" if miss else "")
                cells.append(cell)
            lines += [f"**{cap}**", "", "| " + " | ".join(heads) + " |", "|" + "---|" * len(cols),
                      "| " + " | ".join(cells) + " |", ""]
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text("\n".join(lines))


def main():
    rows = list(csv.DictReader(open(ROOT / "outputs/final/gallery_selection.csv")))
    sec = defaultdict(list)
    for r in rows:
        sec[r["section"]].append(r)
    showcase(sec["showcase"] + sec["showcase_sd21"])
    comparison("guidance", sec["guidance"], False, "gallery_guidance.png")
    comparison("embedding", sec["embedding"], False, "gallery_embedding.png")
    comparison("models", sec["models"], True, "gallery_models.png")
    failures(sec["failures"])
    page(dict(sec))
    print("figures ->", FIG, "| page ->", PAGE)


if __name__ == "__main__":
    main()
