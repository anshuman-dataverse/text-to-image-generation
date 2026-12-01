"""Collect the Milestone 3 results into tables and the overview figure.

- results/metrics_table.{csv,md}: every configuration at the size its experiment used
- results/metrics_common_n.{csv,md}: every configuration again on the first 300 captions, the
  size all sets share, so all rows are comparable (scored from the cached features)
- figures/overview_tradeoff.png: FID against CLIP score for the guidance sweep and the models
- results/sample_size.json, figures/fid_vs_n.png: whether the sample sizes are enough for FID
  (FID and KID against n, FID extrapolated to n -> infinity, ranking stability, reference size)

    python scripts/milestone3/07_summary_tables.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev
from t2i import experiments as m2
from t2i import sample_size

COLS = [("label", "Configuration"), ("n", "n"), ("fid", "FID ↓"), ("kid_x1000", "KID×1000 ↓"),
        ("is", "IS ↑"), ("clip_score", "CLIP ↑"), ("obj_recall", "Obj. recall ↑"),
        ("obj_recall_multi", "Obj. recall, ≥2 objects ↑"), ("seconds_per_image", "s / image")]


def fmt(s: dict, k: str) -> str:
    v = s.get(k)
    if v is None:
        return "–"
    err = {"kid_x1000": "kid_x1000_std", "is": "is_std", "clip_score": "clip_score_ci95",
           "obj_recall": "obj_recall_ci95", "obj_recall_multi": "obj_recall_multi_ci95"}.get(k)
    if isinstance(v, float):
        digits = 3 if k.startswith("obj") else 2
        out = f"{v:.{digits}f}"
        return out + (f" ± {s[err]:.{digits}f}" if err and s.get(err) is not None else "")
    return str(v)


def write_tables(rows: list[tuple[str, dict]], stem: str, title: str):
    res = ev.OUT / "results"
    ev.write_rows([{"experiment": e, **{k: s.get(k) for k, _ in COLS},
                    **{k: s.get(k) for k in ("kid_x1000_std", "is_std", "clip_score_ci95", "obj_recall_ci95",
                                             "obj_all_found", "saturation", "set")}} for e, s in rows],
                  res / f"{stem}.csv")
    lines = [f"**{title}**", "", "| Experiment | " + " | ".join(h for _, h in COLS) + " |",
             "|---|" + "---|" * len(COLS)]
    lines += [f"| {e} | " + " | ".join(fmt(s, k) for k, _ in COLS) + " |" for e, s in rows]
    (res / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    cfg = ev.load_config()
    res = ev.OUT / "results"

    def load(name):
        f = res / name
        return json.loads(f.read_text()) if f.exists() else None

    rows = []
    main_s, guid, emb, mod = (load(f) for f in ("main_eval_summary.json", "guidance_summary.json",
                                                "embedding_summary.json", "models_summary.json"))
    if main_s:
        for p in main_s["per_n"]:
            rows += [("1 · real", p["real"]), ("1 · main", dict(p["generated"], seconds_per_image=main_s["seconds_per_image"]))]
    for exp, data, key in (("2 · guidance", guid, "per_scale"), ("3 · embedding", emb, "per_variant"),
                           ("4 · models", mod, "per_model")):
        if data:
            rows += [(exp, data["real"])] + [(exp, s) for s in data[key]]
    if rows:
        write_tables(rows, "metrics_table", "All configurations at the sample size of their experiment")

    # Every set on the first 300 captions
    n = min(cfg["embedding"]["n_prompts"], cfg["guidance"]["n_prompts"], cfg["models"]["n_prompts"])
    prompts = m2.load_prompts(cfg, n)
    E = ev.Evaluator(cfg)
    real, _ = E.real_items()
    common = [("real", E.evaluate("real", [{"path": r["path"], "caption": r["caption"], "idx": r["idx"]}
                                           for r in real[:n]], "real COCO photos")[0])]
    sets = []
    if guid:
        sets += [("guidance", s["set"], s["label"]) for s in guid["per_scale"]]
    if emb:
        sets += [("embedding", s["set"], s["label"]) for s in emb["per_variant"] if s["set"] != "sd15_w7.5"]
    if mod:
        sets += [("models", s["set"], s["label"]) for s in mod["per_model"] if s["set"] != "sd15_w7.5"]
    for exp, name, label in sets:
        jobs = [j for j in ev.jobs_for(cfg, name, prompts) if j["path"].exists()]
        if len(jobs) == n:
            s, _ = E.evaluate(name, jobs, label)
            common.append((exp, dict(s, seconds_per_image=ev.timing(cfg, name))))
    if len(common) > 1:
        write_tables(common, "metrics_common_n", f"All configurations on the same first {n} captions")

    if guid:
        points = [s for s in (mod or {}).get("per_model", []) if s["model"] != "sd15"]
        plots.tradeoff(guid["per_scale"], points, guid["real"], ev.OUT / "figures" / "overview_tradeoff.png",
                       f"Realism against prompt alignment ({guid['n']} captions)")

    if main_s:
        ss = sample_size.analysis(E, cfg, guidance=guid)
        ev.save_json(ss, res / "sample_size.json")
        plots.sample_size(ss, ev.OUT / "figures" / "fid_vs_n.png")
        print("sample size:", json.dumps({k: ss[k] for k in ("extrapolated", "gap", "reference_size")}))
        if "guidance_ranking" in ss:
            print("guidance ranking:", ss["guidance_ranking"])


if __name__ == "__main__":
    main()
