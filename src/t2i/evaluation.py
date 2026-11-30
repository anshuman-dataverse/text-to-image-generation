"""Milestone 3 evaluation: FID, KID, Inception Score, CLIP score and object presence.

Every image is passed once through Inception-v3 (pool features + logits), CLIP ViT-L/14 and
an open-vocabulary detector (OWLv2, all 80 COCO categories). The outputs are cached per image
set, so any prefix of a set (n = 300, 500, 1000 captions) can be scored without recomputing.

FID and KID compare a set of generated images with 4,000 real COCO photos that are not
used as prompts. The real photos of the prompt captions are scored the same way, which gives
the value a perfect generator would reach at the same sample size (FID is biased upward for
small sets, so values are only compared at equal n).
"""

import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from . import experiments as m2
from .config import CONFIGS, output_dir
from .embeddings import default_device

OUT = output_dir("milestone3")


def load_config(path: str | Path | None = None) -> dict:
    """configs/milestone3.yaml, or the file named by $M3_CONFIG (used for quick local tests)."""
    path = path or os.environ.get("M3_CONFIG") or CONFIGS / "milestone3.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------------------
# COCO categories mentioned in a caption
# --------------------------------------------------------------------------------------------

COCO_CATEGORIES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Words in a caption that name each category. Regular plurals (+s / +es) are matched
# automatically; irregular ones are listed. "orange" only counts in the plural because the
# singular is usually a colour, and "ski" is left out because "ski slope" names no skis.
SYNONYMS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child",
               "children", "kid", "guy", "lady", "ladies", "baby", "babies", "player", "skier",
               "surfer", "skateboarder", "snowboarder", "adult", "teenager", "toddler", "batter",
               "catcher"],
    "bicycle": ["bicycle", "bike"], "car": ["car", "taxi", "suv", "sedan"],
    "motorcycle": ["motorcycle", "motorbike", "moped"],
    "airplane": ["airplane", "plane", "jet", "aircraft", "airliner"], "bus": ["bus"],
    "train": ["train"], "truck": ["truck"],
    "boat": ["boat", "ship", "sailboat", "canoe", "kayak", "yacht"],
    "traffic light": ["traffic light", "stop light", "stoplight", "traffic signal"],
    "fire hydrant": ["fire hydrant", "hydrant"], "stop sign": ["stop sign"],
    "parking meter": ["parking meter"], "bench": ["bench"],
    "bird": ["bird", "seagull", "gull", "pigeon", "duck", "goose", "geese", "parrot", "swan"],
    "cat": ["cat", "kitten", "kitty", "kitties"], "dog": ["dog", "puppy", "puppies"],
    "horse": ["horse", "pony", "ponies"], "sheep": ["sheep", "lamb"],
    "cow": ["cow", "cattle", "bull", "calf", "calves"], "elephant": ["elephant"],
    "bear": ["bear"], "zebra": ["zebra"], "giraffe": ["giraffe"], "backpack": ["backpack"],
    "umbrella": ["umbrella"], "handbag": ["handbag", "purse"], "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "skis": ["skis"],
    "snowboard": ["snowboard"], "sports ball": ["ball", "soccer ball", "tennis ball"],
    "kite": ["kite"], "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "glove", "mitt"], "skateboard": ["skateboard"],
    "surfboard": ["surfboard", "surf board"], "tennis racket": ["tennis racket", "racket", "racquet"],
    "bottle": ["bottle"], "wine glass": ["wine glass"], "cup": ["cup", "mug"], "fork": ["fork"],
    "knife": ["knife", "knives"], "spoon": ["spoon"], "bowl": ["bowl"], "banana": ["banana"],
    "apple": ["apple"], "sandwich": ["sandwich"], "orange": ["oranges"], "broccoli": ["broccoli"],
    "carrot": ["carrot"], "hot dog": ["hot dog", "hotdog"], "pizza": ["pizza"],
    "donut": ["donut", "doughnut"], "cake": ["cake", "cupcake"], "chair": ["chair"],
    "couch": ["couch", "sofa"], "potted plant": ["potted plant", "houseplant", "plant"],
    "bed": ["bed"], "dining table": ["dining table", "table"], "toilet": ["toilet"],
    "tv": ["tv", "television"], "laptop": ["laptop"], "mouse": ["computer mouse", "mouse"],
    "remote": ["remote control", "remote"], "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "cellphone", "smartphone", "phone"], "microwave": ["microwave"],
    "oven": ["oven", "stove"], "toaster": ["toaster"], "sink": ["sink"],
    "refrigerator": ["refrigerator", "fridge"], "book": ["book"], "clock": ["clock"],
    "vase": ["vase"], "scissors": ["scissors"], "teddy bear": ["teddy bear", "stuffed animal"],
    "hair drier": ["hair drier", "hair dryer", "blow dryer"], "toothbrush": ["toothbrush"],
}
assert set(SYNONYMS) == set(COCO_CATEGORIES)

# Detector query for each category: COCO's names, in the words captions use for a few of them
QUERY_NAMES = {"dining table": "table", "potted plant": "plant", "sports ball": "ball",
               "tv": "television", "hair drier": "hair dryer", "cell phone": "mobile phone",
               "remote": "remote control", "mouse": "computer mouse"}

# Longest phrases first, and each match is blanked out, so "teddy bear" is not also a bear
# and "hot dog" is not also a dog.
_PATTERNS = sorted(((w, c) for c, ws in SYNONYMS.items() for w in ws), key=lambda t: -len(t[0]))
_PATTERNS = [(re.compile(rf"\b{re.escape(w)}(?:s|es)?\b"), c) for w, c in _PATTERNS]


def caption_objects(caption: str) -> list[str]:
    """COCO categories named in a caption, in category order."""
    text, found = caption.lower(), set()
    for pat, cat in _PATTERNS:
        if pat.search(text):
            found.add(cat)
            text = pat.sub(" ", text)
    return [c for c in COCO_CATEGORIES if c in found]


# --------------------------------------------------------------------------------------------
# Metrics from cached features
# --------------------------------------------------------------------------------------------

def fid(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (float64)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # tr(sqrt(S1 S2)) = sum of square roots of the eigenvalues of S1 S2 (as in torchmetrics)
    tr_sqrt = np.sqrt(np.linalg.eigvals(s1 @ s2).astype(complex)).real.sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def kid(a: np.ndarray, b: np.ndarray, subset_size: int = 100, subsets: int = 100,
        seed: int = 0) -> tuple[float, float]:
    """Kernel Inception Distance: unbiased MMD^2 with the cubic polynomial kernel, averaged over
    random subsets (Binkowski et al. 2018). Unlike FID it is unbiased for small sets."""
    rng = np.random.default_rng(seed)
    a, b = a.astype(np.float64), b.astype(np.float64)
    m, d = min(subset_size, len(a), len(b)), a.shape[1]
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = [(p @ q.T / d + 1) ** 3 for p, q in ((x, x), (y, y), (x, y))]
        mmd = ((kxx.sum() - np.trace(kxx)) + (kyy.sum() - np.trace(kyy))) / (m * (m - 1)) \
            - 2 * kxy.mean()
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))


def inception_score(logits: np.ndarray, splits: int = 10) -> tuple[float, float]:
    """exp(E_x KL(p(y|x) || p(y))) over `splits` chunks (torchmetrics / Salimans et al. 2016)."""
    z = logits.astype(np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    scores = []
    for chunk in np.array_split(p, splits):
        py = chunk.mean(0, keepdims=True)
        kl = (chunk * (np.log(chunk + 1e-12) - np.log(py + 1e-12))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


def object_recall(owl: np.ndarray, objects: list[list[str]], thr: float) -> dict:
    """Per image: fraction of the caption's COCO objects the detector finds (score >= thr).
    Images whose caption names no COCO object are skipped."""
    col = {c: i for i, c in enumerate(COCO_CATEGORIES)}
    rec, allf, multi = [], [], []
    for s, objs in zip(owl, objects):
        if not objs:
            continue
        hit = [s[col[o]] >= thr for o in objs]
        rec.append(np.mean(hit))
        allf.append(float(all(hit)))
        if len(objs) >= 2:
            multi.append(np.mean(hit))
    out = {"images_with_objects": len(rec)}
    for k, v in (("obj_recall", rec), ("obj_all_found", allf), ("obj_recall_multi", multi)):
        if v:
            out[k], out[k + "_ci95"] = (round(x, 4) for x in m2.mean_ci(v))
    out["images_multi_object"] = len(multi)
    return out


def paired_diff(a: dict, b: dict) -> tuple[float, float, int]:
    """Mean ± 95% CI of a[i] - b[i] over the keys both share."""
    keys = sorted(set(a) & set(b))
    m, e = m2.mean_ci([a[k] - b[k] for k in keys])
    return round(m, 4), round(e, 4), len(keys)


# --------------------------------------------------------------------------------------------
# Feature extraction with a per-set cache
# --------------------------------------------------------------------------------------------

class Evaluator:
    """Extracts and caches Inception, CLIP and detector outputs, then scores image sets."""

    def __init__(self, cfg: dict):
        self.cfg, self.mc = cfg, cfg["metrics"]
        self.device = default_device()
        self.cache = m2.resolve(cfg["outputs"]) / "_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._inception = self._clip = self._owl = None
        self._ref = None

    # -- models ----------------------------------------------------------------------------
    def inception(self):
        if self._inception is None:
            from torchmetrics.image.fid import NoTrainInceptionV3
            self._inception = NoTrainInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).to(self.device)
        return self._inception

    def clip(self):
        if self._clip is None:
            self._clip = m2.ClipScorer(self.mc["clip_model"], self.mc["clip_batch"])
        return self._clip

    def owl(self):
        if self._owl is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            name = self.mc["detector"]
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._owl = (AutoProcessor.from_pretrained(name),
                         AutoModelForZeroShotObjectDetection.from_pretrained(name, torch_dtype=dtype)
                         .to(self.device).eval(), dtype)
        return self._owl

    def free(self):
        self._inception = self._clip = self._owl = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- raw extractors ------------------------------------------------------------------------
    @torch.no_grad()
    def _inception_feats(self, paths: list) -> np.ndarray:
        net, out = self.inception(), []
        bs = self.mc["inception_batch"]
        for i in tqdm(range(0, len(paths), bs), desc="inception", leave=False):
            x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
            x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device)
            f = net._torch_fidelity_forward(x) if hasattr(net, "_torch_fidelity_forward") else net(x)
            out.append(torch.cat([t.reshape(len(x), -1).float() for t in f], 1).cpu().numpy())
        return np.concatenate(out)

    def _clip_feats(self, paths: list) -> np.ndarray:
        return self.clip().images(paths)

    @torch.no_grad()
    def _owl_feats(self, paths: list) -> np.ndarray:
        """Max detection score over all boxes for each of the 80 COCO categories."""
        proc, model, dtype = self.owl()
        queries = [f"a photo of a {QUERY_NAMES.get(c, c)}" for c in COCO_CATEGORIES]
        out, bs = [], self.mc["detector_batch"]
        for i in tqdm(range(0, len(paths), bs), desc="detector", leave=False):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
            inp = proc(text=[queries] * len(ims), images=ims, return_tensors="pt").to(self.device)
            inp["pixel_values"] = inp["pixel_values"].to(dtype)
            logits = model(**inp).logits          # (B, boxes, queries)
            out.append(torch.sigmoid(logits.float()).amax(1).cpu().numpy())
        return np.concatenate(out)

    def features(self, set_name: str, paths: list, kind: str) -> np.ndarray:
        """Rows for `paths` of feature `kind` (inception | clip | owl), computing only the
        images missing from outputs/milestone3/images/_cache/<set>__<kind>.npz."""
        fn = {"inception": self._inception_feats, "clip": self._clip_feats, "owl": self._owl_feats}[kind]
        f = self.cache / f"{set_name}__{kind}.npz"
        have = {}
        if f.exists():
            z = np.load(f, allow_pickle=False)
            have = dict(zip(z["files"].tolist(), z["x"]))
        names = [Path(p).name for p in paths]
        todo = [p for p, n in zip(paths, names) if n not in have]
        if todo:
            for p, row in zip(todo, fn(todo)):
                have[Path(p).name] = row
            keys = sorted(have)
            np.savez(f, files=np.array(keys), x=np.stack([have[k] for k in keys]))
        return np.stack([have[n] for n in names])

    # -- reference set -------------------------------------------------------------------------
    def real_items(self) -> tuple[list[dict], list[dict]]:
        """(prompt photos, reference photos): positions < eval_pool and the rest of the shuffle."""
        prompts = m2.load_prompts(self.cfg, 10 ** 9)
        img_dir = m2.resolve(self.cfg["reference"]["images"])
        for p in prompts:
            p["path"] = img_dir / p["file_name"]
        missing = [p["path"] for p in prompts if not p["path"].exists()]
        if missing:
            raise SystemExit(f"{len(missing)} COCO photos missing (e.g. {missing[0]}); "
                             "run scripts/milestone1/01_prepare_data.py first")
        k = self.cfg["reference"]["eval_pool"]
        lim = self.cfg["reference"].get("ref_limit")  # only for quick local tests
        return prompts[:k], prompts[k:k + lim if lim else None]

    def reference(self) -> np.ndarray:
        if self._ref is None:
            _, ref = self.real_items()
            self._ref = self.features("real", [r["path"] for r in ref], "inception")[:, :2048]
        return self._ref

    # -- scoring -------------------------------------------------------------------------------
    def evaluate(self, set_name: str, items: list[dict], label: str | None = None) -> tuple[dict, list[dict]]:
        """Score one image set. items: dicts with 'path', 'caption', 'idx' (and optional 'seed').
        Returns a summary (FID, KID, IS, CLIP score, object recall, saturation) and per-image rows."""
        paths = [it["path"] for it in items]
        inc = self.features(set_name, paths, "inception")
        pool, logits = inc[:, :2048], inc[:, 2048:]
        img_z = self.features(set_name, paths, "clip")
        owl = self.features(set_name, paths, "owl")
        txt_z = self.text_z([it["caption"] for it in items])
        clip = self.clip().score(img_z, txt_z)
        objects = [caption_objects(it["caption"]) for it in items]
        thr = self.mc["det_threshold"]
        col = {c: i for i, c in enumerate(COCO_CATEGORIES)}

        rows = []
        for it, c, o, objs in zip(items, clip, owl, objects):
            st = m2.image_stats(it["path"])
            found = [x for x in objs if o[col[x]] >= thr]
            rows.append({"set": set_name, "idx": it["idx"], "seed": it.get("seed", ""),
                         "file": Path(it["path"]).name, "caption": it["caption"],
                         "clip_score": round(float(c), 3), "objects": ";".join(objs),
                         "found": ";".join(found), "missed": ";".join(x for x in objs if x not in found),
                         "obj_recall": round(len(found) / len(objs), 3) if objs else "",
                         "saturation": round(st["saturation"], 4), "clipped": round(st["clipped"], 4)})

        ref = self.reference()
        k, kstd = kid(pool, ref, self.mc["kid_subset_size"], self.mc["kid_subsets"])
        is_m, is_s = inception_score(logits, self.mc["is_splits"])
        cm, ce = m2.mean_ci(clip)
        s = {"set": set_name, "label": label or set_name, "n": len(items),
             "fid": round(fid(pool, ref), 3), "kid_x1000": round(1000 * k, 3),
             "kid_x1000_std": round(1000 * kstd, 3), "is": round(is_m, 3), "is_std": round(is_s, 3),
             "clip_score": round(cm, 3), "clip_score_ci95": round(ce, 3),
             **object_recall(owl, objects, thr),
             "obj_recall_at": {f"{t:g}": object_recall(owl, objects, t).get("obj_recall")
                               for t in self.mc["det_thresholds"]},
             "saturation": round(float(np.mean([r["saturation"] for r in rows])), 4),
             "dark_images": int(sum(np.asarray(Image.open(p).convert("L")).mean() < 10 for p in paths))}
        return s, rows

    def text_z(self, captions: list[str]) -> np.ndarray:
        """CLIP text embeddings, cached by caption."""
        f = self.cache / "text__clip.json"
        have = json.loads(f.read_text()) if f.exists() else {}
        todo = sorted(set(c for c in captions if c not in have))
        if todo:
            for c, z in zip(todo, self.clip().texts(todo)):
                have[c] = z.tolist()
            f.write_text(json.dumps(have))
        return np.array([have[c] for c in captions], dtype=np.float32)


# --------------------------------------------------------------------------------------------
# Generation helpers shared by the scripts
# --------------------------------------------------------------------------------------------

def jobs_for(cfg: dict, set_name: str, prompts: list[dict]) -> list[dict]:
    """Caption i always uses seed i (as in Milestone 2), so every set shares prompts and noise."""
    d = m2.resolve(cfg["outputs"]) / set_name
    return [{"path": d / f"{p['idx']:04d}.png", "prompt": p["caption"], "caption": p["caption"],
             "seed": p["idx"], "idx": p["idx"]} for p in prompts]


def generate_set(pipe, cfg: dict, set_name: str, prompts: list[dict], guidance: float | None = None,
                 embed_fn=None) -> list[dict]:
    """Generate the images of a set that are not on disk yet; returns its jobs."""
    dc = cfg["diffusion"]
    w = dc["guidance"] if guidance is None else guidance
    jobs = jobs_for(cfg, set_name, prompts)
    t = m2.run_jobs(pipe, jobs, dc["steps"], w, cfg, set_name, embed_fn=embed_fn)
    print(f"{set_name}:", t)
    m2.merge_timing(m2.resolve(cfg["outputs"]) / "timing.json", set_name, t)
    return jobs


def timing(cfg: dict, set_name: str):
    f = m2.resolve(cfg["outputs"]) / "timing.json"
    return json.loads(f.read_text()).get(set_name, {}).get("seconds_per_image") if f.exists() else None


def free_pipe(pipe) -> None:
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
