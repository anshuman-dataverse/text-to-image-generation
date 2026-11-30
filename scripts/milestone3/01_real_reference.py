"""Real COCO photos as the reference for every Milestone 3 metric.

- Reference set: the 4,000 photos at shuffle positions 1000..4999 (never used as prompts).
  Their Inception features are what FID and KID compare against.
- "Real" row: the photos of the prompt captions (positions 0..999), scored exactly like a
  generated set. Their FID at n = 300/500/1000 is the floor a perfect generator would reach.
- Detector check: object recall of each real photo against its own caption and against
  another photo's caption, at several thresholds. This shows how much of the recall measure
  is the detector and how much is the image.
- Cross-check: our FID (from cached features) against torchmetrics' FrechetInceptionDistance.

Writes outputs/milestone3/results/{real_reference.json, real_reference.csv} and
outputs/milestone3/figures/detector_calibration.png.

    python scripts/milestone3/01_real_reference.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev


def torchmetrics_fid(a_paths, b_paths, device) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance
    m = FrechetInceptionDistance(feature=2048).to(device)
    for paths, real in ((b_paths, True), (a_paths, False)):
        for i in range(0, len(paths), 50):
            x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + 50]])
            m.update(torch.from_numpy(x).permute(0, 3, 1, 2).to(device), real=real)
    return float(m.compute())


def main():
    cfg = ev.load_config()
    E = ev.Evaluator(cfg)
    real, ref = E.real_items()
    print(f"prompt photos: {len(real)}, reference photos: {len(ref)}")
    E.reference()

    items = [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]} for r in real]
    out = {"reference_images": len(ref), "per_n": []}
    for n in sorted(cfg["main"]["report_n"]):
        s, rows = E.evaluate("real", items[:n], "real COCO photos")
        out["per_n"].append(s)
        print(f"n={n}: FID {s['fid']}  KID {s['kid_x1000']}  IS {s['is']}  CLIP {s['clip_score']}  "
              f"obj recall {s.get('obj_recall')}")
    ev.write_rows(rows, ev.OUT / "results" / "real_reference.csv")

    # Detector check: own caption vs a caption of a different photo (a fixed derangement)
    owl = E.features("real", [it["path"] for it in items], "owl")
    objs = [ev.caption_objects(it["caption"]) for it in items]
    shuffled = objs[1:] + objs[:1]
    thr = sorted(set(cfg["metrics"]["det_thresholds"]) | {0.05, 0.15, 0.25, 0.4, 0.5})
    matched = [ev.object_recall(owl, objs, t)["obj_recall"] for t in thr]
    control = [ev.object_recall(owl, shuffled, t)["obj_recall"] for t in thr]
    out["detector_check"] = {"thresholds": thr, "recall_own_caption": matched,
                             "recall_other_caption": control, "threshold_used": cfg["metrics"]["det_threshold"]}
    plots.detector_calibration(thr, matched, control, ev.OUT / "figures" / "detector_calibration.png")

    # CLIP score of a photo with another photo's caption: the chance level of CLIP score
    img_z = E.features("real", [it["path"] for it in items], "clip")
    txt_z = E.text_z([it["caption"] for it in items])
    out["clip_score_other_caption"] = round(float(E.clip().score(img_z, np.roll(txt_z, -1, 0)).mean()), 3)

    # Which COCO objects the captions name
    counts = Counter(o for x in objs for o in x)
    out["captions"] = {"n": len(objs), "with_objects": sum(bool(x) for x in objs),
                       "with_2plus_objects": sum(len(x) >= 2 for x in objs),
                       "mean_objects": round(float(np.mean([len(x) for x in objs])), 3),
                       "top_categories": counts.most_common(20)}

    # Cross-check against torchmetrics on a small subset
    a = [it["path"] for it in items[:200]]
    b = [r["path"] for r in ref[:1000]]
    pool = E.features("real", a + b, "inception")[:, :2048]
    ours = ev.fid(pool[:len(a)], pool[len(a):])
    theirs = torchmetrics_fid(a, b, "cpu" if E.device == "mps" else E.device)  # MPS has no float64
    out["fid_crosscheck"] = {"n_a": len(a), "n_b": len(b), "ours": round(ours, 4), "torchmetrics": round(theirs, 4)}
    print("FID cross-check (ours vs torchmetrics):", round(ours, 4), round(theirs, 4))
    if abs(ours - theirs) > 0.01 * max(1.0, abs(theirs)):
        print("WARNING: FID differs from torchmetrics by more than 1%")

    ev.save_json(out, ev.OUT / "results" / "real_reference.json")
    print(out["detector_check"])
    print(out["captions"])


if __name__ == "__main__":
    main()
