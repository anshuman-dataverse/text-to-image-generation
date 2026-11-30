"""Experiment 2: sensitivity to the classifier-free guidance scale, w ∈ {1, 2, 3, 5, 7.5, 10},
on 500 captions (SD v1.5, DPM-Solver++, 20 steps). w = 7.5 reuses the Experiment 1 images.

Milestone 2 measured CLIP score only. Here FID, KID and Inception Score show what guidance
does to image realism and variety, and object recall checks whether stronger guidance makes
the model draw more of the objects named in the caption.

Writes outputs/milestone3/results/{guidance.csv, guidance_summary.json} and
outputs/milestone3/figures/{guidance_metrics, guidance_tradeoff, guidance_grid}.png.

    python scripts/milestone3/03_guidance_sensitivity.py
    python scripts/milestone3/03_guidance_sensitivity.py --n 100 --scales 1 3 7.5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev
from t2i import experiments as m2


def set_name(w: float) -> str:
    return f"sd15_w{w:g}"


def main():
    cfg = ev.load_config()
    ec, dc = cfg["guidance"], cfg["diffusion"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=ec["n_prompts"])
    ap.add_argument("--scales", type=float, nargs="+", default=ec["scales"])
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    prompts = m2.load_prompts(cfg, args.n)
    if not args.score_only:
        pipe = m2.build_pipeline(cfg, dc["scheduler"])
        for w in args.scales:
            ev.generate_set(pipe, cfg, set_name(w), prompts, guidance=w)
        ev.free_pipe(pipe)

    E = ev.Evaluator(cfg)
    real, _ = E.real_items()
    rs, _ = E.evaluate("real", [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]}
                                for r in real[:args.n]], "real COCO photos")
    summary, all_rows, per_caption = [], [], {}
    for w in args.scales:
        jobs = [j for j in ev.jobs_for(cfg, set_name(w), prompts) if j["path"].exists()]
        if len(jobs) < args.n:
            print(f"w={w:g}: only {len(jobs)} of {args.n} images, skipped")
            continue
        s, rows = E.evaluate(set_name(w), jobs, f"w = {w:g}")
        s.update(guidance=w, seconds_per_image=ev.timing(cfg, set_name(w)))
        summary.append(s)
        all_rows += [dict(r, guidance=w) for r in rows]
        per_caption[w] = ({r["idx"]: r["clip_score"] for r in rows},
                          {r["idx"]: r["obj_recall"] for r in rows if r["obj_recall"] != ""})
        print(f"w={w:g}: FID {s['fid']}  KID {s['kid_x1000']}  IS {s['is']}  CLIP {s['clip_score']}  "
              f"obj {s.get('obj_recall')}")

    ref = dc["guidance"]
    if ref in per_caption:
        for s in summary:
            if s["guidance"] != ref:
                s["clip_vs_default"] = ev.paired_diff(per_caption[s["guidance"]][0], per_caption[ref][0])
                s["obj_vs_default"] = ev.paired_diff(per_caption[s["guidance"]][1], per_caption[ref][1])

    ev.write_rows(all_rows, ev.OUT / "results" / "guidance.csv")
    ev.save_json({"model_id": dc["model_id"], "scheduler": dc["scheduler"], "steps": dc["steps"],
                  "n": args.n, "gpu": m2.gpu_name(), "real": rs, "per_scale": summary},
                 ev.OUT / "results" / "guidance_summary.json")

    figs = ev.OUT / "figures"
    plots.metric_curves(summary, "guidance", "guidance scale w", rs, figs / "guidance_metrics.png",
                        f"Guidance scale sensitivity (SD v1.5, {args.n} COCO captions)")
    plots.tradeoff(summary, [], rs, figs / "guidance_tradeoff.png",
                   f"FID against CLIP score as w changes ({args.n} captions)")
    show = [p for p in prompts if ev.caption_objects(p["caption"])][:5]
    grid = [[ev.jobs_for(cfg, set_name(w), [p])[0]["path"] for w in args.scales] for p in show]
    grid = [[q if q.exists() else None for q in row] for row in grid]
    plots.image_table(grid, [p["caption"] for p in show], [f"w = {w:g}" for w in args.scales],
                      figs / "guidance_grid.png", "Same caption and seed at each guidance scale")


if __name__ == "__main__":
    main()
