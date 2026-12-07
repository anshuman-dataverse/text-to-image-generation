"""Web demo: a Gradio page that generates images for any prompt on the GPU of the machine it runs
on (a Colab T4 in notebooks/web_demo_colab.ipynb) and scores each image the way the project
evaluates: CLIP score and the COCO objects that the OWLv2 detector finds.

    from t2i.web_demo import launch
    launch(share=True)              # prints a public https://....gradio.live link
"""
import gc
import html
import time
from collections import OrderedDict
from pathlib import Path

import gradio as gr
import torch

from . import evaluation as ev
from . import experiments as m2

MAX_ON_GPU, NEED_GB = 2, 5.0   # a T4 holds two SD pipelines next to the CLIP and OWLv2 scorers
MODELS = {"SD v1.5": "sd15", "SD v1.4": "sd14", "SD v2.1-base": "sd21"}
EXAMPLES = [
    ["A cat sitting on a laptop next to a cup of coffee.", 7.5, "SD v1.5"],
    ["A red bicycle, a blue car and a dog next to a park bench.", 7.5, "SD v1.5"],
    ["Ornate cup and saucer clock displayed against red background.", 7.5, "SD v2.1-base"],
    ["A man is at the bottom a ski slope.", 1.0, "SD v1.5"],
]


class Demo:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or ev.load_config()
        self.dc = self.cfg["diffusion"]
        self.out = m2.resolve("outputs/demo")
        self.out.mkdir(parents=True, exist_ok=True)
        self.pipes = OrderedDict()
        self.E = ev.Evaluator(self.cfg)
        self.count = 0
        self.pipe("SD v1.5")
        self.E.clip()
        self.E.owl()
        m2.generate_seeded(self.pipes["SD v1.5"], ["warm-up"], [0], 2, 7.5, self.dc["height"], self.dc["width"])

    def pipe(self, name: str):
        if name in self.pipes:
            self.pipes.move_to_end(name)
            return self.pipes[name]
        self.make_room()
        model_id = self.cfg["models"]["ids"][MODELS[name]]
        try:
            p = m2.load_pipeline(model_id, self.dc["scheduler"], safety_checker=True)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            p = m2.load_pipeline(model_id, self.dc["scheduler"])
        if p.device.type == "cuda":
            p.disable_attention_slicing()
        self.pipes[name] = p
        return p

    def make_room(self, keep: str | None = None, need_gb: float = NEED_GB):
        """Unload the least recently used pipelines until a new one fits on the GPU."""
        if not torch.cuda.is_available():
            return
        while self.pipes and (len(self.pipes) >= MAX_ON_GPU or torch.cuda.mem_get_info()[0] / 2**30 < need_gb):
            victims = [k for k in self.pipes if k != keep]
            if not victims:
                break
            del self.pipes[victims[0]]
            gc.collect()
            torch.cuda.empty_cache()

    def score(self, images: list, prompt: str) -> list[tuple[float, list[tuple[str, bool]]]]:
        paths = []
        for im in images:
            self.count += 1
            p = self.out / f"{self.count:05d}.png"
            im.save(p)
            paths.append(p)
        clip = self.E.clip().score(self.E.clip().images(paths), self.E.clip().texts([prompt] * len(paths)))
        owl = self.E._owl_feats(paths)
        thr = self.cfg["metrics"]["det_threshold"]
        objs = ev.caption_objects(prompt)
        marks = [[(o, bool(owl[i, ev.COCO_CATEGORIES.index(o)] >= thr)) for o in objs] for i in range(len(paths))]
        return list(zip(clip.tolist(), marks))

    def run(self, prompt: str, guidance: float, model: str, seed: int, n: int):
        prompt = (prompt or "").strip()
        if not prompt:
            raise gr.Error("Type a prompt first.")
        seeds = [int(seed) + i for i in range(int(n))]
        t = time.time()
        args = ([prompt] * len(seeds), seeds, self.dc["steps"], float(guidance), self.dc["height"], self.dc["width"])
        try:
            ims = m2.generate_seeded(self.pipe(model), *args)
        except torch.cuda.OutOfMemoryError:
            self.make_room(keep=model, need_gb=99)
            ims = m2.generate_seeded(self.pipe(model), *args)
        dt = (time.time() - t) / len(seeds)
        scored = self.score(ims, prompt)
        gallery = []
        for s, im, (clip, marks) in zip(seeds, ims, scored):
            found = sum(ok for _, ok in marks)
            rec = f" · objects {found}/{len(marks)}" if marks else ""
            gallery.append((im, f"seed {s} · CLIP {clip:.1f}{rec}"))
        meta = (model, guidance, self.dc["steps"], dt)
        return gallery, results_html(seeds, scored, meta)


REAL_CLIP, RANDOM_CLIP, CLIP_MAX = 25.7, 8.7, 35.0


def results_html(seeds: list, scored: list, meta: tuple) -> str:
    model, w, steps, dt = meta
    chips = [f"<span class='pill'>{html.escape(model)}</span>",
             f"<span class='pill'>w = {w:g}</span>",
             f"<span class='pill'>DPM-Solver++ · {steps} steps</span>",
             f"<span class='pill'>{dt:.1f} s / image</span>"]
    cards = []
    for s, (clip, marks) in zip(seeds, scored):
        pct = max(0.0, min(clip / CLIP_MAX, 1.0)) * 100
        objs = "".join(f"<span class='obj {'ok' if ok else 'miss'}'>{'✓' if ok else '✗'} {html.escape(o)}</span>"
                       for o, ok in marks) or "<span class='none'>no COCO object named in the prompt</span>"
        found = f"{sum(ok for _, ok in marks)}/{len(marks)}" if marks else "–"
        cards.append(f"""
<div class='card'>
  <div class='card-head'><span class='seed'>seed {s}</span><span class='found'>objects {found}</span></div>
  <div class='metric'><span>CLIP score</span><b>{clip:.1f}</b></div>
  <div class='bar'><div class='fill' style='width:{pct:.0f}%'></div>
    <div class='tick' style='left:{RANDOM_CLIP / CLIP_MAX * 100:.0f}%' title='real photo, random caption'></div>
    <div class='tick real' style='left:{REAL_CLIP / CLIP_MAX * 100:.0f}%' title='real COCO photos'></div></div>
  <div class='scale'><span style='left:{RANDOM_CLIP / CLIP_MAX * 100:.0f}%'>random caption {RANDOM_CLIP}</span>
    <span class='r' style='left:{REAL_CLIP / CLIP_MAX * 100:.0f}%'>real photos {REAL_CLIP}</span></div>
  <div class='objs'>{objs}</div>
</div>""")
    return f"<div class='meta'>{''.join(chips)}</div><div class='cards'>{''.join(cards)}</div>"


EMPTY = "<div class='empty'>Type a prompt and press Generate. Each image is scored as in the report: " \
        "CLIP score against the prompt, and every COCO object the prompt names checked with OWLv2.</div>"

STUDY = """
<div class='stats'>
  <div class='stat'><b>0.896</b><span>object recall, SD v1.5<br>real photos 0.935</span></div>
  <div class='stat'><b>w = 3–5</b><span>best balance of realism<br>and prompt alignment</span></div>
  <div class='stat'><b>0.940</b><span>object recall, SD v2.1-base<br>as high as real photos</span></div>
  <div class='stat'><b>9.1</b><span>CLIP score with raw BERT<br>23.6 with our adapter</span></div>
</div>"""

HEADER = """
<div class='hero'>
  <div class='kicker'>IE 7615 · Group 1</div>
  <h1>From Words to Worlds</h1>
  <p>Text-to-image with Stable Diffusion, running live on a T4 GPU. Every image is scored for
  prompt alignment with CLIP ViT-L/14 and for the objects it shows with the OWLv2 detector.</p>
</div>"""

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
.hero {padding: 28px 4px 8px;}
.hero .kicker {font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: #f0883e; font-weight: 600;}
.hero h1 {font-size: 42px; line-height: 1.1; margin: 6px 0 10px; font-weight: 800;
  background: linear-gradient(90deg, #ffb26b, #ff6b6b 45%, #a78bfa); -webkit-background-clip: text;
  background-clip: text; color: transparent;}
.hero p {max-width: 760px; color: #a3a8b5; font-size: 15px; margin: 0;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0 6px;}
.stat {border: 1px solid #262a33; border-radius: 12px; padding: 12px 14px; background: #12151b;}
.stat b {display: block; font-size: 22px; color: #f3f4f6;}
.stat span {font-size: 12px; color: #8b92a1; line-height: 1.35;}
.panel {border: 1px solid #262a33 !important; border-radius: 14px !important; background: #0f1217 !important;}
#go {background: linear-gradient(90deg, #f0883e, #e5534b) !important; border: none !important;
  font-size: 16px !important; font-weight: 700 !important; color: white !important;}
#go:hover {filter: brightness(1.08);}
.meta {display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 12px;}
.pill {font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #1b1f27; border: 1px solid #2c313c; color: #c9cdd6;}
.cards {display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px;}
.card {border: 1px solid #262a33; border-radius: 12px; padding: 14px; background: #12151b;}
.card-head {display: flex; justify-content: space-between; font-size: 13px; color: #8b92a1; margin-bottom: 8px;}
.card-head .seed {font-weight: 600; color: #e5e7eb;}
.metric {display: flex; justify-content: space-between; align-items: baseline; color: #a3a8b5; font-size: 13px;}
.metric b {font-size: 24px; color: #f3f4f6;}
.bar {position: relative; height: 8px; border-radius: 6px; background: #232833; margin: 6px 0 4px; overflow: visible;}
.fill {height: 100%; border-radius: 6px; background: linear-gradient(90deg, #a78bfa, #f0883e);}
.tick {position: absolute; top: -3px; width: 2px; height: 14px; background: #5b6170;}
.tick.real {background: #e5e7eb;}
.scale {position: relative; height: 16px; font-size: 11px; color: #6b7280; margin-bottom: 8px;}
.scale span {position: absolute; transform: translateX(-50%); white-space: nowrap;}
.scale span.r {color: #a3a8b5;}
.objs {display: flex; flex-wrap: wrap; gap: 6px;}
.obj {font-size: 12px; padding: 3px 9px; border-radius: 999px; font-weight: 600;}
.obj.ok {background: rgba(46, 160, 67, .15); color: #56d364; border: 1px solid rgba(46, 160, 67, .4);}
.obj.miss {background: rgba(248, 81, 73, .12); color: #ff7b72; border: 1px solid rgba(248, 81, 73, .4);}
.none {font-size: 12px; color: #6b7280;}
.empty {border: 1px dashed #2c313c; border-radius: 12px; padding: 18px; color: #8b92a1; font-size: 14px;}
.foot {color: #6b7280; font-size: 12px; padding: 6px 2px 18px;}
@media (max-width: 800px) {.stats {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 32px;}}
"""

DARK = "() => { document.body.classList.add('dark'); }"


def theme():
    return gr.themes.Base(primary_hue="orange", neutral_hue="slate",
                          font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
        body_background_fill_dark="#0b0d12", block_background_fill_dark="#0f1217",
        block_border_color_dark="#262a33", input_background_fill_dark="#161a21",
        slider_color_dark="#f0883e", block_radius="14px")


GR6 = int(gr.__version__.split(".")[0]) >= 6


def style() -> dict:
    return {"theme": theme(), "css": CSS, "js": DARK}


def build(demo: Demo) -> gr.Blocks:
    with gr.Blocks(title="From Words to Worlds", **({} if GR6 else style())) as app:
        gr.HTML(HEADER)
        gr.HTML(STUDY)
        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                with gr.Group(elem_classes="panel"):
                    prompt = gr.Textbox(label="Prompt", lines=3,
                                        placeholder="A dog playing with a frisbee in a park.")
                    guidance = gr.Slider(1, 12, value=7.5, step=0.5, label="Guidance scale w",
                                         info="1 = no guidance · 3–5 best in our study · 7.5 default · 12 oversaturated")
                    model = gr.Dropdown(list(MODELS), value="SD v1.5", label="Model",
                                        info="v1.4 and v1.5 use CLIP ViT-L/14, v2.1-base uses OpenCLIP ViT-H/14")
                    with gr.Row():
                        seed = gr.Number(value=0, precision=0, label="Seed", info="same seed, same noise")
                        n = gr.Slider(1, 4, value=2, step=1, label="Images", info="consecutive seeds")
                go = gr.Button("Generate", variant="primary", elem_id="go", size="lg")
                gr.Examples(EXAMPLES, inputs=[prompt, guidance, model], label="Try a COCO caption")
            with gr.Column(scale=3):
                gallery = gr.Gallery(label="Images", columns=2, height=520, object_fit="contain",
                                     elem_classes="panel")
                summary = gr.HTML(EMPTY)
        gr.HTML("<div class='foot'>512 × 512 · DPM-Solver++ 20 steps · safety checker on · "
                "code and results in the project repository</div>")
        go.click(demo.run, [prompt, guidance, model, seed, n], [gallery, summary])
        prompt.submit(demo.run, [prompt, guidance, model, seed, n], [gallery, summary])
    return app


_DEMO = None
_APP = None


def prefetch(demo: Demo):
    """Download every model's weights to the disk cache so that switching models only loads from disk."""
    from huggingface_hub import snapshot_download
    for name in MODELS:
        snapshot_download(demo.cfg["models"]["ids"][MODELS[name]])


def launch(share: bool = True, password: str | None = None, preload_all: bool = False):
    global _DEMO, _APP
    if _APP is not None:
        _APP.close()
    if _DEMO is None:
        _DEMO = Demo()
    demo = _DEMO
    if preload_all:
        prefetch(demo)
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"ready on {m2.gpu_name()}, {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    app = build(demo)
    app.queue(max_size=16)
    auth = ("ie7615", password) if password else None
    app.launch(share=share, auth=auth, debug=False, **(style() if GR6 else {}))
    _APP = app
    return app
