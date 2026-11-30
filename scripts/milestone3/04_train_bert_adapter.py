"""Train the BERT -> CLIP adapter used by the bert_adapter embedding variant (Experiment 3).

The SD v1.5 U-Net only understands CLIP ViT-L/14's 77x768 token output. To test BERT as the
text encoder without retraining the U-Net, a small Transformer (77 learned queries that
cross-attend to BERT-base's token states) is trained to predict CLIP's output for the same
caption, with MSE in per-dimension normalised units. BERT, CLIP and the U-Net stay frozen.

Training captions: the cleaned COCO captions of every image that is not a prompt image
(shuffle positions >= 1000), so no evaluation caption or its sibling captions is seen.
200 of those images are held out for validation.

Writes outputs/milestone3/images/bert_adapter.pt (on Drive), outputs/milestone3/results/adapter_training.json
and outputs/milestone3/figures/adapter_training.png.

    python scripts/milestone3/04_train_bert_adapter.py
    python scripts/milestone3/04_train_bert_adapter.py --epochs 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # make the t2i package importable

from t2i import eval_plots as plots
from t2i import evaluation as ev
from t2i import experiments as m2
from t2i.embeddings import default_device
from t2i.text_variants import Bert, BertToClipAdapter, cosine_lr


def main():
    cfg = ev.load_config()
    ac = cfg["adapter"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=ac["epochs"])
    args = ap.parse_args()
    torch.manual_seed(0)
    device = default_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Captions, excluding every image whose caption is a prompt
    prompt_images = {p["image_id"] for p in m2.load_prompts(cfg, cfg["reference"]["eval_pool"])}
    records = [json.loads(line) for line in open(m2.resolve(ac["captions"]))]
    records = [r for r in records if str(r["image_id"]) not in prompt_images]
    rng = np.random.default_rng(0)
    rng.shuffle(records)
    val_rec, train_rec = records[:ac["val_images"]], records[ac["val_images"]:]
    train = [c for r in train_rec for c in r["captions"]]
    val = [c for r in val_rec for c in r["captions"]]
    print(f"excluded {len(prompt_images)} prompt images; train {len(train)} captions "
          f"({len(train_rec)} images), val {len(val)} captions ({len(val_rec)} images)")

    # Frozen encoders: BERT (input) and SD's own CLIP text encoder (target)
    from transformers import CLIPTextModel, CLIPTokenizer
    mid = cfg["diffusion"]["model_id"]
    ctok = CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer")
    cte = CLIPTextModel.from_pretrained(mid, subfolder="text_encoder", torch_dtype=dtype).to(device).eval()
    bert = Bert(ac["bert_model"], device, dtype)

    @torch.no_grad()
    def clip_target(texts):
        ids = ctok(texts, padding="max_length", max_length=ctok.model_max_length, truncation=True,
                   return_tensors="pt").input_ids.to(device)
        return cte(ids)[0].float(), ids

    adapter = BertToClipAdapter(d_in=bert.model.config.hidden_size, d_out=cte.config.hidden_size,
                                n_tokens=ctok.model_max_length, layers=ac["layers"], heads=ac["heads"]).to(device)
    print(f"adapter parameters: {sum(p.numel() for p in adapter.parameters()) / 1e6:.1f}M")

    # Per-position, per-dimension statistics of the CLIP targets (on up to 4,000 train captions)
    bs = ac["batch_size"]
    s1 = s2 = None
    stat = train[:4000]
    for i in range(0, len(stat), bs):
        t, _ = clip_target(stat[i:i + bs])
        s1 = t.sum(0) if s1 is None else s1 + t.sum(0)
        s2 = (t ** 2).sum(0) if s2 is None else s2 + (t ** 2).sum(0)
    mu = s1 / len(stat)
    adapter.mu.copy_(mu)
    adapter.sd.copy_((s2 / len(stat) - mu ** 2).clamp_min(1e-6).sqrt().clamp_min(1e-2))
    adapter.bos.copy_(mu[0])

    opt = torch.optim.AdamW(adapter.parameters(), lr=ac["lr"], weight_decay=ac["weight_decay"])
    steps_per_epoch = (len(train) + bs - 1) // bs
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, total, max(1, total // 20)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def loss_fn(texts, train_mode):
        h, m = bert(texts)
        t, ids = clip_target(texts)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            y = adapter.forward_normalised(h.float(), m)
        y = y.float()
        loss = F.mse_loss(y[:, 1:], ((t - adapter.mu) / adapter.sd)[:, 1:])
        return loss, y, t, ids

    @torch.no_grad()
    def validate():
        adapter.eval()
        losses, tok_cos, eos_cos = [], [], []
        for i in range(0, len(val), bs):
            loss, y, t, ids = loss_fn(val[i:i + bs], False)
            pred = y * adapter.sd + adapter.mu
            losses.append(loss.item() * len(ids))
            tok_cos.append(F.cosine_similarity(pred[:, 1:], t[:, 1:], dim=-1).mean(1))
            eos = (ids == ctok.eos_token_id).int().argmax(-1)
            r = torch.arange(len(ids), device=ids.device)
            eos_cos.append(F.cosine_similarity(pred[r, eos], t[r, eos], dim=-1))
        adapter.train()
        return (sum(losses) / len(val), torch.cat(tok_cos).mean().item(), torch.cat(eos_cos).mean().item())

    # Reference points: raw BERT (padded to 77) and the per-position mean of CLIP
    with torch.no_grad():
        raw, mean_cos = [], []
        for i in range(0, len(val), bs):
            h, _ = bert(val[i:i + bs], pad_to=ctok.model_max_length)
            t, _ = clip_target(val[i:i + bs])
            if h.shape[-1] == t.shape[-1]:
                raw.append(F.cosine_similarity(h.float()[:, 1:], t[:, 1:], dim=-1).mean(1))
            mean_cos.append(F.cosine_similarity(adapter.mu[None, 1:].expand_as(t[:, 1:]), t[:, 1:], dim=-1).mean(1))
    refs = {"bert_raw_token_cos": round(torch.cat(raw).mean().item(), 4) if raw else None,
            "clip_mean_token_cos": round(torch.cat(mean_cos).mean().item(), 4)}
    print("reference cosines:", refs)

    log, t0 = [], time.time()
    adapter.train()
    for ep in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        run = []
        for i in range(0, len(train), bs):
            loss, *_ = loss_fn([train[j] for j in order[i:i + bs]], True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run.append(loss.item())
        vl, tc, ec = validate()
        log.append({"epoch": ep, "train_loss": round(float(np.mean(run)), 4), "val_loss": round(vl, 4),
                    "val_token_cos": round(tc, 4), "val_eos_cos": round(ec, 4),
                    "minutes": round((time.time() - t0) / 60, 2)})
        print(log[-1])

    out = m2.resolve(cfg["outputs"]) / "bert_adapter.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hparams": adapter.hparams, "state_dict": adapter.state_dict(), "bert_model": ac["bert_model"],
                "clip_model": mid}, out)
    print("saved", out)
    ev.save_json({"bert_model": ac["bert_model"], "target": f"{mid} text_encoder",
                  "train_captions": len(train), "val_captions": len(val), "excluded_prompt_images": len(prompt_images),
                  "parameters_millions": round(sum(p.numel() for p in adapter.parameters()) / 1e6, 2),
                  "hparams": adapter.hparams, "config": ac, "gpu": m2.gpu_name(), "reference": refs, "log": log},
                 ev.OUT / "results" / "adapter_training.json")
    plots.adapter_curve(log, ev.OUT / "figures" / "adapter_training.png")


if __name__ == "__main__":
    main()
