"""Experiment 3: which text embedding conditions the SD v1.5 U-Net, on 300 captions
(DPM-Solver++, 20 steps, w = 7.5, same seeds). See src/t2i/text_variants.py:

  clip (default, reuses Experiment 1), clip_penultimate, clip_pooled, bert_raw, bert_adapter

The unconditional branch of classifier-free guidance uses the same variant applied to the
empty caption. Besides the image metrics, the script records how far each variant's
embedding is from the default CLIP embedding of the same caption (cosine per token).

Writes outputs/milestone3/results/{embedding.csv, embedding_summary.json} and
outputs/milestone3/figures/{embedding_metrics, embedding_grid}.png.

    python scripts/milestone3/05_embedding_choice.py
    python scripts/milestone3/05_embedding_choice.py --n 50 --variants clip clip_pooled
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev
from t2i import experiments as m2
from t2i.text_variants import make_embed_fn

LABELS = {"clip": "CLIP last layer (default)", "clip_penultimate": "CLIP penultimate layer",
          "clip_pooled": "CLIP sentence vector only", "bert_raw": "BERT, no adapter",
          "bert_adapter": "BERT + adapter"}


def set_name(v: str) -> str:
    return "sd15_w7.5" if v == "clip" else f"sd15_emb_{v}"


def main():
    cfg = ev.load_config()
    ec, dc = cfg["embedding"], cfg["diffusion"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=ec["n_prompts"])
    ap.add_argument("--variants", nargs="+", default=ec["variants"])
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    prompts = m2.load_prompts(cfg, args.n)
    adapter = m2.resolve(cfg["outputs"]) / "bert_adapter.pt"
    variants = [v for v in args.variants if v != "bert_adapter" or adapter.exists()]
    if len(variants) < len(args.variants):
        print(f"{adapter} not found (run 04_train_bert_adapter.py): bert_adapter skipped")

    emb_stats = {}
    pipe = None if args.score_only else m2.build_pipeline(cfg, dc["scheduler"])
    if pipe is not None:
        clip_fn = make_embed_fn(pipe, "clip")
        texts = [p["caption"] for p in prompts[:64]]
        ref = clip_fn(texts).float()
        for v in variants:
            fn = make_embed_fn(pipe, v, cfg["adapter"]["bert_model"], adapter)
            e = fn(texts).float()
            emb_stats[v] = {"token_cos_to_clip": round(F.cosine_similarity(e[:, 1:], ref[:, 1:], dim=-1).mean().item(), 4),
                            "mean_token_norm": round(e[:, 1:].norm(dim=-1).mean().item(), 3)}
            if v != "clip":
                ev.generate_set(pipe, cfg, set_name(v), prompts, embed_fn=fn)
            del fn
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        ev.free_pipe(pipe)
    stats_file = m2.resolve(cfg["outputs"]) / "_cache" / "embedding_stats.json"
    if emb_stats:
        ev.save_json(emb_stats, stats_file)
    elif stats_file.exists():
        emb_stats = json.loads(stats_file.read_text())

    E = ev.Evaluator(cfg)
    real, _ = E.real_items()
    rs, _ = E.evaluate("real", [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]}
                                for r in real[:args.n]], "real COCO photos")
    summary, all_rows, per_caption = [], [], {}
    for v in variants:
        jobs = [j for j in ev.jobs_for(cfg, set_name(v), prompts) if j["path"].exists()]
        if len(jobs) < args.n:
            print(f"{v}: only {len(jobs)} of {args.n} images, skipped")
            continue
        s, rows = E.evaluate(set_name(v), jobs, LABELS[v])
        s.update(variant=v, seconds_per_image=ev.timing(cfg, set_name(v)), **emb_stats.get(v, {}))
        summary.append(s)
        all_rows += [dict(r, variant=v) for r in rows]
        per_caption[v] = ({r["idx"]: r["clip_score"] for r in rows},
                          {r["idx"]: r["obj_recall"] for r in rows if r["obj_recall"] != ""})
        print(f"{v}: FID {s['fid']}  KID {s['kid_x1000']}  IS {s['is']}  CLIP {s['clip_score']}  "
              f"obj {s.get('obj_recall')}  {emb_stats.get(v, {})}")
    if "clip" in per_caption:
        for s in summary:
            if s["variant"] != "clip":
                s["clip_vs_default"] = ev.paired_diff(per_caption[s["variant"]][0], per_caption["clip"][0])
                s["obj_vs_default"] = ev.paired_diff(per_caption[s["variant"]][1], per_caption["clip"][1])

    ev.write_rows(all_rows, ev.OUT / "results" / "embedding.csv")
    ev.save_json({"model_id": dc["model_id"], "scheduler": dc["scheduler"], "steps": dc["steps"],
                  "guidance": dc["guidance"], "n": args.n, "gpu": m2.gpu_name(), "real": rs,
                  "per_variant": summary}, ev.OUT / "results" / "embedding_summary.json")

    figs = ev.OUT / "figures"
    plots.metric_bars(summary, rs, figs / "embedding_metrics.png",
                      f"Text embedding fed to the SD v1.5 U-Net ({args.n} COCO captions)")
    show = [p for p in prompts if ev.caption_objects(p["caption"])][:5]
    vs = [s["variant"] for s in summary]
    grid = [[ev.jobs_for(cfg, set_name(v), [p])[0]["path"] for v in vs] for p in show]
    grid = [[q if q.exists() else None for q in row] for row in grid]
    plots.image_table(grid, [p["caption"] for p in show], [LABELS[v] for v in vs], figs / "embedding_grid.png",
                      "Same caption and seed with each text embedding")


if __name__ == "__main__":
    main()
