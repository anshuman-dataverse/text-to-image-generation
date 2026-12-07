"""Web demo: a Gradio page that generates images for any prompt on the GPU of the machine it runs
on (a Colab T4 in notebooks/web_demo_colab.ipynb) and scores each image the way the project
evaluates: CLIP score and the COCO objects that the OWLv2 detector finds.

    from t2i.web_demo import launch
    launch(share=True)              # prints a public https://....gradio.live link
"""
import time
from pathlib import Path

import gradio as gr
import torch

from . import evaluation as ev
from . import experiments as m2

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
        self.pipes = {}
        self.E = ev.Evaluator(self.cfg)
        self.count = 0
        self.pipe("SD v1.5")
        self.E.clip()
        self.E.owl()
        m2.generate_seeded(self.pipes["SD v1.5"], ["warm-up"], [0], 2, 7.5, self.dc["height"], self.dc["width"])

    def pipe(self, name: str):
        if name not in self.pipes:
            model_id = self.cfg["models"]["ids"][MODELS[name]]
            try:
                p = m2.load_pipeline(model_id, self.dc["scheduler"], safety_checker=True)
            except Exception:
                p = m2.load_pipeline(model_id, self.dc["scheduler"])
            if p.device.type == "cuda":
                p.disable_attention_slicing()
            self.pipes[name] = p
        return self.pipes[name]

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
        ims = m2.generate_seeded(self.pipe(model), [prompt] * len(seeds), seeds, self.dc["steps"],
                                 float(guidance), self.dc["height"], self.dc["width"])
        dt = (time.time() - t) / len(seeds)
        scored = self.score(ims, prompt)
        gallery, rows = [], []
        for s, im, (clip, marks) in zip(seeds, ims, scored):
            found = sum(ok for _, ok in marks)
            objs = "  ".join(("✓ " if ok else "✗ ") + o for o, ok in marks)
            rec = f" · objects {found}/{len(marks)}" if marks else ""
            gallery.append((im, f"seed {s} · CLIP {clip:.1f}{rec}"))
            rows.append(f"| {s} | {clip:.1f} | {objs or 'none of the 80 COCO categories named'} |")
        objs = ev.caption_objects(prompt)
        summary = "\n".join([
            f"**{model}**, w = {guidance:g}, DPM-Solver++ {self.dc['steps']} steps, {dt:.1f} s per image",
            "",
            "| seed | CLIP score | objects (✓ found, ✗ missed) |",
            "|---|---|---|",
            *rows,
            "",
            f"Objects checked: {', '.join(objs) if objs else 'none'}",
        ])
        return gallery, summary


def build(demo: Demo) -> gr.Blocks:
    with gr.Blocks(title="From Words to Worlds") as app:
        gr.Markdown("# From Words to Worlds: text-to-image with Stable Diffusion\n"
                    "IE 7615 Group 1 · each image is scored with CLIP score (ViT-L/14) and the COCO "
                    "objects found by OWLv2")
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(label="Prompt", lines=2, placeholder="A dog playing with a frisbee in a park.")
                with gr.Row():
                    guidance = gr.Slider(1, 12, value=7.5, step=0.5, label="Guidance scale w")
                    model = gr.Dropdown(list(MODELS), value="SD v1.5", label="Model")
                with gr.Row():
                    seed = gr.Number(value=0, precision=0, label="Seed")
                    n = gr.Slider(1, 4, value=2, step=1, label="Images")
                go = gr.Button("Generate", variant="primary")
            with gr.Column(scale=3):
                gallery = gr.Gallery(label="Images", columns=2, height=560)
                summary = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=[prompt, guidance, model])
        go.click(demo.run, [prompt, guidance, model, seed, n], [gallery, summary])
        prompt.submit(demo.run, [prompt, guidance, model, seed, n], [gallery, summary])
    return app


def launch(share: bool = True, password: str | None = None, preload_all: bool = False):
    demo = Demo()
    if preload_all:
        for name in MODELS:
            demo.pipe(name)
    if torch.cuda.is_available():
        print("ready on", m2.gpu_name())
    app = build(demo)
    app.queue(max_size=16)
    auth = ("ie7615", password) if password else None
    app.launch(share=share, auth=auth, debug=False)
    return app
