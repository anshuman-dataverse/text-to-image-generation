"""Is the sample size enough for FID? (Milestone 3)

FID is biased upward for small samples: the bias falls roughly as 1/n (Chong & Forsyth, 2020),
and with 2,048-d features the covariance of fewer than 2,048 images is rank-deficient. This
module measures, from the cached Inception features only (no new images):

1. FID and KID of the real prompt photos and of SD v1.5 at n = 100 ... 1,000 (several random
   subsets per n), and FID extrapolated to n -> infinity by fitting FID(n) = FID_inf + a/n.
2. Whether the ranking of the guidance scales is the same at n = 300 and at the full 500.
3. How FID changes with the size of the reference set (1,000 to 4,000 real photos).
"""

import numpy as np

from . import experiments as m2
from . import evaluation as ev


class RefStats:
    """Mean, covariance and covariance square root of the reference set, computed once, so each
    FID needs one symmetric eigen-decomposition: tr sqrt(S_r^1/2 S_g S_r^1/2) = tr sqrt(S_g S_r)."""

    def __init__(self, ref: np.ndarray):
        r = ref.astype(np.float64)
        self.mu, s = r.mean(0), np.cov(r, rowvar=False)
        w, v = np.linalg.eigh(s)
        self.root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        self.tr = np.trace(s)

    def fid(self, a: np.ndarray) -> float:
        a = a.astype(np.float64)
        s = np.cov(a, rowvar=False)
        ev_ = np.linalg.eigvalsh(self.root @ s @ self.root)
        return float(((a.mean(0) - self.mu) ** 2).sum() + np.trace(s) + self.tr
                     - 2 * np.sqrt(np.clip(ev_, 0, None)).sum())


def _curve(stats: RefStats, feats: np.ndarray, ref: np.ndarray, ns: list[int], reps: int, rng) -> list[dict]:
    out = []
    for n in ns:
        idx = [np.arange(n)] if n >= len(feats) else [rng.choice(len(feats), n, replace=False) for _ in range(reps)]
        f = [stats.fid(feats[i]) for i in idx]
        k = [ev.kid(feats[i], ref, min(100, n), 50, seed=j)[0] * 1000 for j, i in enumerate(idx)]
        out.append({"n": int(n), "subsets": len(idx), "fid": round(float(np.mean(f)), 3),
                    "fid_std": round(float(np.std(f)), 3), "kid_x1000": round(float(np.mean(k)), 3),
                    "kid_x1000_std": round(float(np.std(k)), 3)})
    return out


def _extrapolate(curve: list[dict], n_min: int = 200) -> dict:
    pts = [c for c in curve if c["n"] >= n_min]
    if len(pts) < 2:
        return {}
    x = np.array([1 / c["n"] for c in pts])
    y = np.array([c["fid"] for c in pts])
    a, c0 = np.polyfit(x, y, 1)
    return {"fid_inf": round(float(c0), 2), "slope": round(float(a), 1),
            "fit_rmse": round(float(np.sqrt(np.mean((a * x + c0 - y) ** 2))), 3),
            "n_used": [c["n"] for c in pts]}


def _spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analysis(E: "ev.Evaluator", cfg: dict, main_set: str = "sd15_w7.5", reps: int = 5,
             guidance: dict | None = None) -> dict:
    rng = np.random.default_rng(0)
    real, _ = E.real_items()
    ref = E.reference()
    stats = RefStats(ref)

    n_main = cfg["main"]["n_prompts"]
    jobs = [j for j in ev.jobs_for(cfg, main_set, m2.load_prompts(cfg, n_main)) if j["path"].exists()]
    gen = E.features(main_set, [j["path"] for j in jobs], "inception")[:, :2048]
    real_f = E.features("real", [r["path"] for r in real], "inception")[:, :2048]
    top = min(len(gen), len(real_f))
    ns = sorted({n for n in (100, 200, 300, 500, 750) if n < top} | {top})

    out = {"feature_dim": int(ref.shape[1]), "reference_images": int(len(ref)), "reps_per_n": reps,
           "curves": {"real": _curve(stats, real_f[:top], ref, ns, reps, rng),
                      "generated": _curve(stats, gen[:top], ref, ns, reps, rng)}}
    out["extrapolated"] = {k: _extrapolate(v) for k, v in out["curves"].items()}
    out["gap"] = [{"n": r["n"], "fid_gap": round(g["fid"] - r["fid"], 3),
                   "kid_x1000_gap": round(g["kid_x1000"] - r["kid_x1000"], 3)}
                  for r, g in zip(out["curves"]["real"], out["curves"]["generated"])]

    # FID of the full generated set against reference sets of different sizes
    sizes = sorted({m for m in (1000, 2000, 3000) if m < len(ref)} | {len(ref)})
    out["reference_size"] = [{"reference_images": m, "fid": round(ev.fid(gen[:top], ref[:m]), 3)} for m in sizes]

    # Ranking of the guidance scales at a smaller n against the full n
    if guidance:
        n_full, n_small = guidance["n"], min(300, guidance["n"])
        prompts = m2.load_prompts(cfg, n_full)
        rows = []
        for s in guidance["per_scale"]:
            js = [j for j in ev.jobs_for(cfg, s["set"], prompts) if j["path"].exists()]
            if len(js) < n_full:
                continue
            f = E.features(s["set"], [j["path"] for j in js], "inception")[:, :2048]
            rows.append({"guidance": s["guidance"], "fid_small_n": round(stats.fid(f[:n_small]), 3),
                         "fid_full_n": round(stats.fid(f), 3)})
        if len(rows) >= 3:
            a = [r["fid_small_n"] for r in rows]
            b = [r["fid_full_n"] for r in rows]
            out["guidance_ranking"] = {"n_small": n_small, "n_full": n_full, "per_scale": rows,
                                       "spearman": round(_spearman(a, b), 3),
                                       "same_order": bool(np.array_equal(np.argsort(a), np.argsort(b))),
                                       "best_w_small": rows[int(np.argmin(a))]["guidance"],
                                       "best_w_full": rows[int(np.argmin(b))]["guidance"]}
    return out
