"""Experiment 4: three pre-trained text-to-image models with the same 500 captions, seeds,
sampler (DPM-Solver++, 20 steps) and guidance (w = 7.5):

  SD v1.4   CompVis/stable-diffusion-v1-4            CLIP ViT-L/14 text encoder
  SD v1.5   stable-diffusion-v1-5 (Experiment 1)     CLIP ViT-L/14, longer training than v1.4
  SD v2.1   stable-diffusion-2-1-base (512 px)       OpenCLIP ViT-H/14 text encoder, new U-Net

Writes outputs/milestone3/results/{models.csv, models_summary.json} and
outputs/milestone3/figures/{models_metrics, models_grid, models_category_recall}.png.

    python scripts/milestone3/06_model_comparison.py
    python scripts/milestone3/06_model_comparison.py --n 100 --models sd15 sd21
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev
from t2i import experiments as m2

LABELS = {"sd14": "SD v1.4", "sd15": "SD v1.5", "sd21": "SD v2.1-base"}


def set_name(m: str) -> str:
    return "sd15_w7.5" if m == "sd15" else f"{m}_w7.5"


def main():
    cfg = ev.load_config()
    ec, dc = cfg["models"], cfg["diffusion"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=ec["n_prompts"])
    ap.add_argument("--models", nargs="+", default=list(ec["ids"]))
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    prompts = m2.load_prompts(cfg, args.n)
    if not args.score_only:
        for m in args.models:
            jobs = ev.jobs_for(cfg, set_name(m), prompts)
            if all(j["path"].exists() for j in jobs):
                continue
            dc["model_id"] = ec["ids"][m]
            pipe = m2.build_pipeline(cfg, dc["scheduler"])
            ev.generate_set(pipe, cfg, set_name(m), prompts)
            ev.free_pipe(pipe)

    E = ev.Evaluator(cfg)
    real, _ = E.real_items()
    rs, real_rows = E.evaluate("real", [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]}
                                        for r in real[:args.n]], "real COCO photos")
    summary, all_rows, per_caption, by_model = [], [], {}, {}
    for m in args.models:
        jobs = [j for j in ev.jobs_for(cfg, set_name(m), prompts) if j["path"].exists()]
        if len(jobs) < args.n:
            print(f"{m}: only {len(jobs)} of {args.n} images, skipped")
            continue
        s, rows = E.evaluate(set_name(m), jobs, LABELS.get(m, m))
        s.update(model=m, model_id=ec["ids"][m], seconds_per_image=ev.timing(cfg, set_name(m)))
        summary.append(s)
        by_model[m] = rows
        all_rows += [dict(r, model=m) for r in rows]
        per_caption[m] = ({r["idx"]: r["clip_score"] for r in rows},
                          {r["idx"]: r["obj_recall"] for r in rows if r["obj_recall"] != ""})
        print(f"{m}: FID {s['fid']}  KID {s['kid_x1000']}  IS {s['is']}  CLIP {s['clip_score']}  "
              f"obj {s.get('obj_recall')}  dark {s['dark_images']}")
    if "sd15" in per_caption:
        for s in summary:
            if s["model"] != "sd15":
                s["clip_vs_sd15"] = ev.paired_diff(per_caption[s["model"]][0], per_caption["sd15"][0])
                s["obj_vs_sd15"] = ev.paired_diff(per_caption[s["model"]][1], per_caption["sd15"][1])

    # Recall per COCO category for each model (categories named in >= 10 captions)
    hits = defaultdict(lambda: defaultdict(list))
    for name, rows in [("real photos", real_rows)] + [(LABELS.get(m, m), r) for m, r in by_model.items()]:
        for x in rows:
            for o in x["objects"].split(";") if x["objects"] else []:
                hits[o][name].append(o in x["found"].split(";"))
    cats = sorted((c for c in hits if len(hits[c]["real photos"]) >= 10), key=lambda c: -len(hits[c]["real photos"]))
    per_cat = {c: {k: round(float(np.mean(v)), 3) for k, v in hits[c].items()} | {"captions": len(hits[c]["real photos"])}
               for c in cats}

    ev.write_rows(all_rows, ev.OUT / "results" / "models.csv")
    ev.save_json({"scheduler": dc["scheduler"], "steps": dc["steps"], "guidance": dc["guidance"], "n": args.n,
                  "gpu": m2.gpu_name(), "real": rs, "per_model": summary, "per_category": per_cat},
                 ev.OUT / "results" / "models_summary.json")

    figs = ev.OUT / "figures"
    plots.metric_bars(summary, rs, figs / "models_metrics.png",
                      f"Pre-trained models, same captions, seeds and sampler ({args.n} COCO captions)")
    if cats:
        names = ["real photos"] + [LABELS.get(m, m) for m in by_model]
        plots.category_recall(cats, {k: [per_cat[c].get(k, np.nan) for c in cats] for k in names},
                              [per_cat[c]["captions"] for c in cats], figs / "models_category_recall.png")
    show = [p for p in prompts if len(ev.caption_objects(p["caption"])) >= 2][:5]
    ms = [s["model"] for s in summary]
    grid = [[real[p["idx"]]["path"]] + [ev.jobs_for(cfg, set_name(m), [p])[0]["path"] for m in ms] for p in show]
    plots.image_table(grid, [p["caption"] for p in show], ["real photo"] + [LABELS.get(m, m) for m in ms],
                      figs / "models_grid.png", "Same caption and seed with each model")


if __name__ == "__main__":
    main()
