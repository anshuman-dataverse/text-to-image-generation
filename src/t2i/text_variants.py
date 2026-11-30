"""Text embeddings for the SD U-Net's cross-attention (Milestone 3, embedding choice).

The U-Net of SD v1.5 was trained on the 77x768 last-layer output of the CLIP ViT-L/14 text
encoder. The variants change what it receives instead:

  clip              last layer of CLIP (the default; identical to the pipeline's own encoding)
  clip_penultimate  second-to-last layer + CLIP's final layer norm ("CLIP skip")
  clip_pooled       every position after BOS replaced by the EOS (sentence) embedding, so the
                    U-Net sees the sentence summary but no per-word embeddings
  bert_raw          BERT-base last layer padded to 77 tokens, fed in directly (same width, 768,
                    but a space the U-Net has never seen)
  bert_adapter      BERT-base followed by a small Transformer trained to map it onto CLIP's
                    77x768 output (scripts/milestone3/04_train_bert_adapter.py)
"""

import math

import torch
import torch.nn as nn

VARIANTS = ["clip", "clip_penultimate", "clip_pooled", "bert_raw", "bert_adapter"]


class BertToClipAdapter(nn.Module):
    """77 learned queries cross-attend to BERT's token states (Transformer decoder) and are
    projected to CLIP's width. Trained with MSE against CLIP's per-token output, normalised per
    dimension. Position 0 (BOS) is the same vector for every CLIP prompt, so it is copied."""

    def __init__(self, d_in: int = 768, d_out: int = 768, n_tokens: int = 77, layers: int = 4,
                 heads: int = 8, d_model: int | None = None):
        super().__init__()
        d_model = d_model or d_out
        self.hparams = dict(d_in=d_in, d_out=d_out, n_tokens=n_tokens, layers=layers, heads=heads,
                            d_model=d_model)
        self.inp = nn.Linear(d_in, d_model)
        self.queries = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, d_out)
        self.register_buffer("bos", torch.zeros(d_out))
        self.register_buffer("mu", torch.zeros(n_tokens, d_out))   # target mean per position/dim
        self.register_buffer("sd", torch.ones(n_tokens, d_out))    # target std per position/dim

    def forward_normalised(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)
        y = self.dec(q, self.inp(h), memory_key_padding_mask=~mask.bool())
        return self.out(self.norm(y))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.forward_normalised(h, mask) * self.sd + self.mu
        y[:, 0] = self.bos
        return y


def cosine_lr(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


class Bert:
    """Frozen BERT returning token states and the attention mask."""

    def __init__(self, name: str, device, dtype):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[str], pad_to: int | None = None):
        t = self.tok(texts, padding="max_length" if pad_to else True, max_length=pad_to or 77,
                     truncation=True, return_tensors="pt").to(self.device)
        return self.model(**t).last_hidden_state, t["attention_mask"]


@torch.no_grad()
def clip_hidden(pipe, texts: list[str], output_hidden_states: bool = False):
    tok = pipe.tokenizer(texts, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt")
    ids = tok.input_ids.to(pipe.device)
    return ids, pipe.text_encoder(ids, output_hidden_states=output_hidden_states)


def make_embed_fn(pipe, variant: str, bert_name: str | None = None, adapter_path=None):
    """Returns texts -> (B, 77, D) prompt embeddings on the pipeline's device and dtype."""
    dtype = pipe.unet.dtype
    cross_dim = pipe.unet.config.cross_attention_dim

    if variant == "clip":
        def fn(texts):
            return clip_hidden(pipe, texts)[1][0].to(dtype)

    elif variant == "clip_penultimate":
        te = pipe.text_encoder  # transformers < 5 nests the layers in .text_model
        final_norm = getattr(te, "text_model", te).final_layer_norm

        def fn(texts):
            out = clip_hidden(pipe, texts, output_hidden_states=True)[1]
            return final_norm(out.hidden_states[-2]).to(dtype)

    elif variant == "clip_pooled":
        eos_id = pipe.tokenizer.eos_token_id

        def fn(texts):
            ids, out = clip_hidden(pipe, texts)
            h = out[0]
            eos = (ids == eos_id).int().argmax(-1)          # first EOS = end of the caption
            pooled = h[torch.arange(len(h)), eos]
            y = h.clone()
            y[:, 1:] = pooled[:, None]
            return y.to(dtype)

    elif variant in ("bert_raw", "bert_adapter"):
        bert = Bert(bert_name, pipe.device, dtype)
        width = bert.model.config.hidden_size
        if variant == "bert_raw":
            if width != cross_dim:
                raise ValueError(f"BERT width {width} != U-Net cross-attention width {cross_dim}")

            def fn(texts):
                return bert(texts, pad_to=77)[0].to(dtype)
        else:
            state = torch.load(adapter_path, map_location="cpu", weights_only=False)
            adapter = BertToClipAdapter(**state["hparams"])
            adapter.load_state_dict(state["state_dict"])
            adapter = adapter.to(pipe.device).eval()

            @torch.no_grad()
            def fn(texts):
                h, m = bert(texts)
                return adapter(h.float(), m).to(dtype)
    else:
        raise ValueError(f"unknown embedding variant {variant}")
    return fn
