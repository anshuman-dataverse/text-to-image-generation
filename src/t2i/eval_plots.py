"""Figures for the Milestone 3 report."""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .experiment_plots import image_table  # noqa: F401  (re-exported for the scripts)

BLUE, GREEN, ORANGE, RED, PURPLE, GREY = "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3", "#7F7F7F"
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE, "#937860", "#DA8BC3"]

METRICS = [("fid", "FID ↓", None), ("kid_x1000", "KID ×1000 ↓", "kid_x1000_std"),
           ("is", "Inception Score ↑", "is_std"), ("clip_score", "CLIP score ↑", "clip_score_ci95"),
           ("obj_recall", "object recall ↑", "obj_recall_ci95")]


def _thumb(path, size=256):
    return Image.open(path).convert("RGB").resize((size, size))


def _save(fig, out: Path):
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def alignment_gallery(real: list[dict], gen: list[dict], out: Path, title: str = ""):
    """Real photo (top) and generated image (bottom) for each caption, with the caption's COCO
    objects the detector found (green) and missed (red)."""
    n = len(gen)
    fig, axes = plt.subplots(2, n, figsize=(2.7 * n, 7.4), squeeze=False)
    for c in range(n):
        for r, row in enumerate((real[c], gen[c])):
            ax = axes[r, c]
            ax.imshow(_thumb(row["path"]))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(textwrap.fill(row["caption"], 30), fontsize=7.5)
            found = [x for x in row["found"].split(";") if x]
            missed = [x for x in row["missed"].split(";") if x]
            ax.text(0.0, -0.04, "✓ " + ", ".join(found) if found else "", transform=ax.transAxes,
                    color=GREEN, fontsize=7.5, va="top")
            ax.text(0.0, -0.13, "✗ " + ", ".join(missed) if missed else "", transform=ax.transAxes,
                    color=RED, fontsize=7.5, va="top")
            ax.text(1.0, -0.04, f"CLIP {row['clip_score']:.1f}", transform=ax.transAxes, fontsize=7,
                    ha="right", va="top", color=GREY)
        axes[0, c].set_ylabel("real photo" if c == 0 else "", fontsize=9)
        axes[1, c].set_ylabel("generated" if c == 0 else "", fontsize=9)
    fig.tight_layout(h_pad=3.0, rect=(0, 0, 1, 0.97) if title else None)
    if title:
        fig.suptitle(title, fontsize=11)
    _save(fig, out)


def metric_curves(summary: list[dict], xkey: str, xlabel: str, real: dict | None, out: Path,
                  title: str = ""):
    """One panel per metric against a numeric setting (e.g. guidance scale)."""
    x = [s[xkey] for s in summary]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.4 * len(METRICS), 3.3))
    for ax, (k, label, err) in zip(axes, METRICS):
        y = [s.get(k, np.nan) for s in summary]
        e = [s.get(err, 0) for s in summary] if err else None
        ax.errorbar(x, y, yerr=e, marker="o", color=BLUE, capsize=3)
        if real and k in real:
            ax.axhline(real[k], ls="--", color=GREEN, lw=1.2, label="real photos")
        ax.set(xlabel=xlabel, title=label)
        ax.grid(alpha=0.3)
    if real:
        axes[0].legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92) if title else None)
    if title:
        fig.suptitle(title, fontsize=11)
    _save(fig, out)


def tradeoff(curve: list[dict], points: list[dict], real: dict | None, out: Path, title: str = ""):
    """FID against CLIP score: the guidance curve, plus single configurations as markers."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    if curve:
        ax.plot([s["clip_score"] for s in curve], [s["fid"] for s in curve], "-o", color=BLUE,
                label="SD v1.5, guidance sweep")
        for s in curve:
            ax.annotate(f"w={s['guidance']:g}", (s["clip_score"], s["fid"]), textcoords="offset points",
                        xytext=(5, 4), fontsize=8, color=BLUE)
    for i, p in enumerate(points):
        ax.scatter(p["clip_score"], p["fid"], marker="s", s=50, color=PALETTE[(i + 1) % len(PALETTE)],
                   label=p["label"], zorder=3)
    if real:
        ax.scatter(real["clip_score"], real["fid"], marker="*", s=160, color=GREEN,
                   label="real COCO photos", zorder=3)
    ax.set(xlabel="CLIP score ↑ (prompt alignment)", ylabel="FID ↓ (image realism)",
           title=title or "Realism against prompt alignment")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def metric_bars(summary: list[dict], real: dict | None, out: Path, title: str = ""):
    """Bar chart per metric for categorical settings (embedding variants, models)."""
    labels = [s["label"] for s in summary]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.3 * len(METRICS), 3.6))
    for ax, (k, label, err) in zip(axes, METRICS):
        y = [s.get(k, np.nan) for s in summary]
        e = [s.get(err, 0) for s in summary] if err else None
        ax.bar(range(len(y)), y, yerr=e, color=[PALETTE[i % len(PALETTE)] for i in range(len(y))],
               capsize=3)
        if real and k in real:
            ax.axhline(real[k], ls="--", color=GREEN, lw=1.2, label="real photos")
        ax.set_xticks(range(len(y)), labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
    if real:
        axes[0].legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92) if title else None)
    if title:
        fig.suptitle(title, fontsize=11)
    _save(fig, out)


def detector_calibration(thresholds, matched, shuffled, out: Path):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(thresholds, matched, "-o", color=GREEN, label="real photo, its own caption")
    ax.plot(thresholds, shuffled, "-o", color=RED, label="real photo, another image's caption")
    ax.set(xlabel="detector score threshold", ylabel="object recall",
           title="Detector check on real COCO photos", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def category_recall(cats: list[str], series: dict[str, list[float]], counts: list[int], out: Path):
    """Object recall per COCO category (categories named in enough captions)."""
    fig, ax = plt.subplots(figsize=(max(7, 0.42 * len(cats)), 3.8))
    k = len(series)
    for i, (name, v) in enumerate(series.items()):
        ax.bar(np.arange(len(cats)) + (i - (k - 1) / 2) * 0.8 / k, v, width=0.8 / k,
               color=[GREEN, BLUE, ORANGE, RED][i % 4], label=name)
    ax.set_xticks(range(len(cats)), [f"{c} ({n})" for c, n in zip(cats, counts)], rotation=60,
                  ha="right", fontsize=8)
    ax.set(ylabel="object recall", ylim=(0, 1.22), yticks=np.arange(0, 1.01, 0.2),
           title="Recall of each object named in the caption")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=k, loc="upper center", frameon=False)
    fig.tight_layout()
    _save(fig, out)


def adapter_curve(log: list[dict], out: Path):
    ep = [r["epoch"] for r in log]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(ep, [r["train_loss"] for r in log], "-o", color=BLUE, label="train")
    axes[0].plot(ep, [r["val_loss"] for r in log], "-o", color=ORANGE, label="validation")
    axes[0].set(xlabel="epoch", ylabel="MSE (per-dimension normalised)", title="Adapter loss")
    axes[0].legend()
    axes[1].plot(ep, [r["val_token_cos"] for r in log], "-o", color=GREEN, label="all 76 positions")
    axes[1].plot(ep, [r["val_eos_cos"] for r in log], "-o", color=PURPLE, label="EOS position")
    axes[1].set(xlabel="epoch", ylabel="cosine to CLIP", title="Validation: similarity to CLIP output",
                ylim=(0, 1))
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def clip_vs_objects(rows: list[dict], out: Path):
    """CLIP score against object recall for multi-object captions: CLIP score barely notices a
    missing object."""
    r = [x for x in rows if x["objects"].count(";") >= 1]
    groups = sorted(set(x["obj_recall"] for x in r))
    data = [[x["clip_score"] for x in r if x["obj_recall"] == g] for g in groups]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.boxplot(data, positions=range(len(groups)), widths=0.6)
    ax.set_xticks(range(len(groups)), [f"{g:.2f}\n(n={len(d)})" for g, d in zip(groups, data)], fontsize=8)
    ax.set(xlabel="fraction of the caption's objects found", ylabel="CLIP score",
           title="CLIP score against object recall (captions naming ≥ 2 objects)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def sample_size(res: dict, out: Path):
    """FID and KID against the number of images, real photos and SD v1.5, with the 1/n fit."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for key, label, color in (("real", "real COCO photos", GREEN), ("generated", "SD v1.5 (w = 7.5)", BLUE)):
        c = res["curves"][key]
        n = np.array([p["n"] for p in c])
        axes[0].errorbar(n, [p["fid"] for p in c], yerr=[p["fid_std"] for p in c], marker="o", capsize=3,
                         color=color, label=label)
        fit = res["extrapolated"].get(key)
        if fit:
            xs = np.linspace(min(fit["n_used"]), n.max() * 3, 200)
            axes[0].plot(xs, fit["fid_inf"] + fit["slope"] / xs, ls="--", lw=1, color=color)
            axes[0].axhline(fit["fid_inf"], ls=":", lw=1, color=color)
            axes[0].annotate(f"FID∞ ≈ {fit['fid_inf']:.1f}", (xs[-1], fit["fid_inf"]), fontsize=8, color=color,
                             ha="right", va="bottom" if key == "generated" else "top")
        axes[1].errorbar(n, [p["kid_x1000"] for p in c], yerr=[p["kid_x1000_std"] for p in c], marker="o",
                         capsize=3, color=color, label=label)
    axes[0].set(xlabel="number of images n", ylabel="FID ↓", title="FID falls with n (dashed: FID∞ + a/n fit)")
    axes[1].set(xlabel="number of images n", ylabel="KID ×1000 ↓", title="KID does not depend on n")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)
