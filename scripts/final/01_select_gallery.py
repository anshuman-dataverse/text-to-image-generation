"""Pick the images of the final gallery from the Milestone 3 per-image scores.

Writes outputs/final/gallery_selection.csv with one row per image: section, set, file, idx,
caption, CLIP score, objects found and missed, and the matching COCO photo.

    python scripts/final/01_select_gallery.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

RES = ROOT / "outputs/milestone3/results"
OUT = ROOT / "outputs/final"


def load(name: str) -> dict:
    by_set = defaultdict(dict)
    with open(RES / name) as f:
        for r in csv.DictReader(f):
            r["idx"] = int(r["idx"])
            r["clip_score"] = float(r["clip_score"])
            r["obj_recall"] = float(r["obj_recall"]) if r["obj_recall"] else None
            r["n_obj"] = len([o for o in r["objects"].split(";") if o])
            by_set[r["set"]][r["idx"]] = r
    return by_set


def distinct(rows, k: int, used: set) -> list:
    """Highest-ranked rows whose main object has not been picked yet, one image per caption."""
    out, seen = [], set()
    for r in rows:
        key = r["objects"].split(";")[0]
        if r["idx"] in used or key in seen:
            continue
        out.append(r)
        seen.add(key)
        used.add(r["idx"])
        if len(out) == k:
            break
    return out


def prompt_photos(n: int) -> dict:
    """COCO file of caption i, from the same seeded shuffle as t2i.experiments.load_prompts."""
    cfg = yaml.safe_load(open(ROOT / "configs/milestone3.yaml"))["prompts"]
    with open(ROOT / cfg["manifest"]) as f:
        rows = list(csv.DictReader(f))
    order = np.random.default_rng(cfg["seed"]).permutation(len(rows))
    return {i: rows[j]["file_name"] for i, j in enumerate(order[:n])}


def main():
    photos = prompt_photos(1000)
    main_ = load("main_eval.csv")
    guid = load("guidance.csv")
    emb = load("embedding.csv")
    mod = load("models.csv")
    sd15 = main_["sd15_w7.5"]
    used: set = set()
    picks = []

    def add(section, set_name, rows):
        src = {**guid, **emb, **mod, **main_}[set_name]
        for r in rows:
            picks.append((section, set_name, src[r["idx"]]))

    good = sorted((r for r in sd15.values() if r["n_obj"] >= 2 and r["obj_recall"] == 1.0),
                  key=lambda r: -r["clip_score"])
    showcase = distinct(good, 12, used)
    add("showcase", "sd15_w7.5", showcase)

    sd21 = mod["sd21_w7.5"]
    best21 = sorted((r for r in sd21.values() if r["n_obj"] >= 2 and r["obj_recall"] == 1.0),
                    key=lambda r: -r["clip_score"])
    add("showcase_sd21", "sd21_w7.5", distinct(best21, 6, used))

    gain = [r for i, r in guid["sd15_w1"].items()
            if r["n_obj"] >= 2 and guid["sd15_w5"][i]["obj_recall"] == 1.0 and i not in used]
    gain.sort(key=lambda r: r["clip_score"] - sd15[r["idx"]]["clip_score"])
    g_rows = distinct(gain, 4, used)
    for s in ["sd15_w1", "sd15_w2", "sd15_w3", "sd15_w5", "sd15_w7.5", "sd15_w10"]:
        add("guidance", s, g_rows)

    rec = [r for i, r in emb["sd15_emb_bert_adapter"].items()
           if r["obj_recall"] == 1.0 and r["n_obj"] >= 1 and sd15[i]["obj_recall"] == 1.0 and i not in used]
    rec.sort(key=lambda r: -r["clip_score"])
    e_rows = distinct(rec, 4, used)
    for s in ["sd15_w7.5", "sd15_emb_clip_penultimate", "sd15_emb_clip_pooled",
              "sd15_emb_bert_raw", "sd15_emb_bert_adapter"]:
        add("embedding", s, e_rows)

    better = [r for i, r in sd21.items()
              if r["n_obj"] >= 2 and r["obj_recall"] == 1.0 and sd15[i]["obj_recall"] < 1.0 and i not in used]
    better.sort(key=lambda r: sd15[r["idx"]]["obj_recall"])
    m_rows = distinct(better, 4, used)
    for s in ["sd14_w7.5", "sd15_w7.5", "sd21_w7.5"]:
        add("models", s, m_rows)

    fails = sorted((r for r in sd15.values() if r["n_obj"] >= 2 and r["obj_recall_real"]
                    and float(r["obj_recall_real"]) == 1.0 and r["idx"] not in used),
                   key=lambda r: (r["obj_recall"], r["clip_score"]))
    add("failures", "sd15_w7.5", distinct(fails, 8, used))

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["section", "set", "file", "idx", "caption", "clip_score", "found", "missed", "photo"]
    with open(OUT / "gallery_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for section, set_name, r in picks:
            w.writerow({"section": section, "set": set_name, "file": r["file"], "idx": r["idx"],
                        "caption": r["caption"], "clip_score": r["clip_score"], "found": r["found"],
                        "missed": r["missed"], "photo": photos[r["idx"]]})
    counts = defaultdict(int)
    for s, _, _ in picks:
        counts[s] += 1
    print(dict(counts), "->", OUT / "gallery_selection.csv")


if __name__ == "__main__":
    main()
