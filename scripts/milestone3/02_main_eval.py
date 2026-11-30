"""Experiment 1: SD v1.5 at the default settings (DPM-Solver++, 20 steps, w = 7.5) on 1,000
COCO captions, scored with FID, KID, Inception Score, CLIP score and object recall.

Every metric is reported at n = 300, 500 and 1000 captions, next to the real photos of the same
captions at the same n (FID depends on n). The images are reused by the guidance, embedding and
model experiments, which use the first 500 or 300 captions.

Writes outputs/milestone3/results/{main_eval.csv, main_eval_summary.json} and
outputs/milestone3/figures/{main_alignment_gallery, main_failures, main_category_recall,
main_clip_vs_objects}.png. Images go to outputs/milestone3/images/sd15_w7.5/.

    python scripts/milestone3/02_main_eval.py
    python scripts/milestone3/02_main_eval.py --n 100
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

SET = "sd15_w7.5"


def main():
    cfg = ev.load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["main"]["n_prompts"])
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    dc = cfg["diffusion"]

    prompts = m2.load_prompts(cfg, args.n)
    if not args.score_only:
        pipe = m2.build_pipeline(cfg, dc["scheduler"])
        jobs = ev.generate_set(pipe, cfg, SET, prompts)
        ev.free_pipe(pipe)
    jobs = [j for j in ev.jobs_for(cfg, SET, prompts) if j["path"].exists()]

    E = ev.Evaluator(cfg)
    real, _ = E.real_items()
    real_items = [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]} for r in real]
    summary = {"model_id": dc["model_id"], "scheduler": dc["scheduler"], "steps": dc["steps"],
               "guidance": dc["guidance"], "gpu": m2.gpu_name(), "batch_size": dc["batch_size"],
               "seconds_per_image": ev.timing(cfg, SET), "per_n": []}
    for n in sorted(x for x in cfg["main"]["report_n"] if x <= len(jobs)) or [len(jobs)]:
        g, rows = E.evaluate(SET, jobs[:n], "SD v1.5")
        r, real_rows = E.evaluate("real", real_items[:n], "real COCO photos")
        summary["per_n"].append({"n": n, "generated": g, "real": r})
        print(f"n={n}  generated: FID {g['fid']}  KID {g['kid_x1000']}  IS {g['is']}  CLIP {g['clip_score']}"
              f"  obj {g.get('obj_recall')}\n        real:      FID {r['fid']}  KID {r['kid_x1000']}"
              f"  IS {r['is']}  CLIP {r['clip_score']}  obj {r.get('obj_recall')}")

    # Paired per-caption comparison with the real photo of the same caption
    by_idx = {x["idx"]: x for x in real_rows}
    gen_clip = {x["idx"]: x["clip_score"] for x in rows}
    real_clip = {x["idx"]: by_idx[x["idx"]]["clip_score"] for x in rows}
    gen_obj = {x["idx"]: x["obj_recall"] for x in rows if x["obj_recall"] != ""}
    real_obj = {k: by_idx[k]["obj_recall"] for k in gen_obj}
    summary["paired_vs_real"] = {"clip_score": ev.paired_diff(gen_clip, real_clip),
                                 "obj_recall": ev.paired_diff(gen_obj, real_obj)}
    for x in rows:
        x["clip_score_real"] = by_idx[x["idx"]]["clip_score"]
        x["obj_recall_real"] = by_idx[x["idx"]]["obj_recall"]
    ev.write_rows(rows, ev.OUT / "results" / "main_eval.csv")

    # Recall per COCO category, generated vs real, for categories named in >= 15 captions
    hits = defaultdict(lambda: [[], []])
    for x in rows:
        rr = by_idx[x["idx"]]
        for o in x["objects"].split(";") if x["objects"] else []:
            hits[o][0].append(o in x["found"].split(";"))
            hits[o][1].append(o in rr["found"].split(";"))
    cats = sorted((c for c in hits if len(hits[c][0]) >= 15), key=lambda c: -len(hits[c][0]))
    summary["per_category"] = {c: {"captions": len(hits[c][0]), "generated": round(float(np.mean(hits[c][0])), 3),
                                   "real": round(float(np.mean(hits[c][1])), 3)} for c in cats}
    ev.save_json(summary, ev.OUT / "results" / "main_eval_summary.json")

    figs = ev.OUT / "figures"
    if cats:
        plots.category_recall(cats, {"real photos": [summary["per_category"][c]["real"] for c in cats],
                                     "SD v1.5": [summary["per_category"][c]["generated"] for c in cats]},
                              [len(hits[c][0]) for c in cats], figs / "main_category_recall.png")
    plots.clip_vs_objects(rows, figs / "main_clip_vs_objects.png")

    # Gallery: the first 8 captions that name at least two COCO objects
    path = {x["idx"]: j["path"] for x, j in zip(rows, jobs)}
    multi = [x for x in rows if x["objects"].count(";") >= 1][:8]
    gen = [dict(x, path=path[x["idx"]]) for x in multi]
    rea = [dict(by_idx[x["idx"]], path=real[x["idx"]]["path"]) for x in multi]
    if gen:
        plots.alignment_gallery(rea, gen, figs / "main_alignment_gallery.png",
                                "Prompt against image: objects named in the caption that the detector finds (✓) or not (✗)")
    # Failures: multi-object captions where the real photo has every object and the image the fewest
    fails = sorted((x for x in rows if x["objects"].count(";") >= 1 and by_idx[x["idx"]]["obj_recall"] == 1),
                   key=lambda x: (x["obj_recall"], x["clip_score"]))[:8]
    if fails:
        plots.alignment_gallery([dict(by_idx[x["idx"]], path=real[x["idx"]]["path"]) for x in fails],
                                [dict(x, path=path[x["idx"]]) for x in fails], figs / "main_failures.png",
                                "Lowest object recall where the real photo shows every object")


if __name__ == "__main__":
    main()
