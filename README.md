# Generative Deep Learning Project: From Words to Worlds

**IE 7615, Northeastern University, Fall 2026, Group 1**

Text-to-image generation with Transformer text encoders and pre-trained latent diffusion models (Stable Diffusion v1.4, v1.5 and v2.1-base) on COCO captions. We study classifier-free guidance, the text embedding given to the U-Net (CLIP variants, BERT and a trained BERT-to-CLIP adapter), schedulers and sampling steps, and the model version. Images are evaluated for realism with FID, KID and Inception Score against held-out COCO photos, and for prompt alignment with CLIP score and per-object recall from an open-vocabulary detector.

## Team

| Member | NUID | Responsibilities |
|---|---|---|
| Anshuman Singh | 002590892 | model integration, diffusion image generation, repository management |
| Rohan Prakash Krishna Prakash | 002317798 | dataset collection, cleaning, preprocessing and validation |
| Sree Ramya Pasala | 002301508 | CLIP embedding pipeline, evaluation, visualizations, technical documentation |

## Milestones

| Milestone | Task | Status | Documents |
|---|---|---|---|
| 1 | Dataset, text-to-embedding pipeline, first samples | Done | [Report (PDF)](docs/milestone1/Milestone1_Report.pdf), [Report (Markdown)](docs/milestone1/Milestone1_Report.md), [One-page proposal](docs/milestone1/Milestone1_Proposal.pdf), [Submission (proposal + report)](docs/milestone1/Milestone1_Submission.pdf) |
| 2 | Baseline generation, guidance, scheduler and noise-schedule tuning | Done | [Report (PDF)](docs/milestone2/Milestone2_Report.pdf), [Report (Markdown)](docs/milestone2/Milestone2_Report.md) |
| 3 | FID / KID / IS / CLIP / object-recall evaluation, guidance and embedding sensitivity, model comparison | Done | [Report (PDF)](docs/milestone3/Milestone3_Report.pdf), [Report (Markdown)](docs/milestone3/Milestone3_Report.md), [Evaluation notebook](notebooks/milestone3_colab.ipynb), [Executed run](notebooks/milestone3_colab_executed.ipynb) |
| 4 | Final report (IEEE, with ethical reflection), curated gallery, presentation and live demo | Done | [Final report (PDF)](docs/final/Final_Report.pdf), [LaTeX source](docs/final/Final_Report.tex), [Gallery](docs/final/Gallery.md), [Live demo notebook](notebooks/demo_live_prompts.ipynb) |

## Repository structure

```
├── configs/                  settings for each milestone
│   ├── milestone1.yaml       data, text encoder and diffusion settings
│   ├── milestone2.yaml       experiment settings (prompts, guidance scales, schedulers, steps)
│   └── milestone3.yaml       evaluation settings (metrics, detector, guidance, embeddings, models)
├── docs/
│   ├── milestone1/           proposal and report (.md and .pdf), combined submission PDF
│   ├── milestone2/           report (.md and .pdf)
│   ├── milestone3/           draft report: methods and results (.md and .pdf)
│   ├── final/                final report (IEEE LaTeX source and PDF), gallery page
│   └── build/                build_pdfs.sh and the PDF styles
├── notebooks/
│   ├── milestone1_colab.ipynb   Milestone 1 on Google Colab, with the outputs of our run
│   ├── milestone2_colab.ipynb   Milestone 2 experiments on Google Colab
│   ├── milestone3_colab.ipynb   Milestone 3 evaluation notebook
│   ├── milestone3_colab_executed.ipynb   the run used for the Milestone 3 report, with outputs
│   ├── final_gallery_colab.ipynb   exports the gallery images from Google Drive
│   ├── web_demo_colab.ipynb     web demo: Gradio page on the Colab GPU with a public link
│   └── demo_live_prompts.ipynb  live demo: any prompt, scored with CLIP score and detected objects
├── outputs/
│   ├── milestone1/
│   │   ├── results/          dataset_stats.json, pairs_manifest.csv, subset_checks.json,
│   │   │                     embedding_checks.json, conditioning_check*.json, samples/
│   │   ├── figures/          figures used in the report
│   │   └── logs/             console log of each script, with the git commit it ran
│   ├── milestone2/           same layout (generated images stay on Google Drive)
│   ├── milestone3/           same layout
│   └── final/                gallery_selection.csv, gallery/ (82 generated images and their COCO photos), figures/
├── scripts/
│   ├── milestone1/
│   │   ├── 01_prepare_data.py      download COCO val2017, clean, build the pair subset, resize
│   │   ├── 02_encode_captions.py   cache CLIP (or BERT) embeddings for every caption
│   │   ├── 03_embedding_checks.py  caption similarity and text-to-image retrieval
│   │   └── 04_sample_prompts.py    5 prompt-to-image samples and the conditioning check
│   ├── milestone2/
│   │   ├── 01_baseline.py          baseline over COCO captions with CLIP score
│   │   ├── 02_guidance_sweep.py    classifier-free guidance scale sweep
│   │   ├── 03_scheduler_sweep.py   scheduler x sampling steps sweep
│   │   └── 04_noise_schedule.py    noise schedule shape (timestep / sigma spacing) sweep
│   ├── milestone3/
│   │   ├── 01_real_reference.py       real COCO photos: FID/KID reference, real-photo row, detector check
│   │   ├── 02_main_eval.py            SD v1.5 on 1,000 captions: FID, KID, IS, CLIP, object recall
│   │   ├── 03_guidance_sensitivity.py guidance scale sweep with all metrics
│   │   ├── 04_train_bert_adapter.py   trains the BERT -> CLIP embedding adapter
│   │   ├── 05_embedding_choice.py     text embedding given to the U-Net (CLIP / BERT variants)
│   │   ├── 06_model_comparison.py     SD v1.4, v1.5 and v2.1-base
│   │   └── 07_summary_tables.py       tables of all configurations, overview figure, FID sample-size check
│   └── final/
│       ├── 01_select_gallery.py       picks the gallery images from the Milestone 3 per-image scores
│       ├── 02_export_gallery.py       copies them and their COCO photos into outputs/final/gallery/
│       ├── 03_report_figures.py       shorter comparison grids for the two-column report
│       └── 04_gallery_figures.py      gallery figures and docs/final/Gallery.md
├── src/t2i/                  shared code
│   ├── config.py             paths and config loading
│   ├── data.py               COCO download, caption cleaning, preprocessing, pair checks
│   ├── embeddings.py         CLIP / BERT text encoder wrapper
│   ├── generate.py           Stable Diffusion pipeline, schedulers, image grids
│   ├── plots.py              Milestone 1 figures
│   ├── experiments.py        Milestone 2 helpers: seeded generation, CLIP score
│   ├── experiment_plots.py   Milestone 2 figures
│   ├── evaluation.py         Milestone 3: cached Inception/CLIP/detector features, FID, KID, IS, object recall
│   ├── text_variants.py      Milestone 3: text-embedding variants and the BERT -> CLIP adapter
│   ├── sample_size.py        Milestone 3: FID and KID against the number of images, FID extrapolated to n → ∞
│   └── eval_plots.py         Milestone 3 figures
├── data/                     COCO download and processed images (git-ignored, created by script 01)
└── requirements.txt
```

---

## Milestone 1: Dataset, text embeddings and first samples

- **Dataset:** COCO Captions 2017 val, 5,000 images with 25,014 captions (about 5 each). Captions are cleaned (whitespace and punctuation normalized; captions under 3 words and exact duplicates dropped, leaving 25,000). Images are resized on the shorter side, center-cropped to 512×512 and normalized to [-1, 1].
- **Image-caption pair subset:** 5,000 pairs, one caption per image picked at random with seed 42, with annotator placeholders such as "I am unable to see an image above." skipped. The manifest is [`pairs_manifest.csv`](outputs/milestone1/results/pairs_manifest.csv) (image_id, caption_id, file_name, caption). [`subset_checks.json`](outputs/milestone1/results/subset_checks.json) records 0 missing images, 0 empty captions and 0 duplicate image or caption IDs.
- **Text encoder:** `openai/clip-vit-large-patch14`. Its per-token output (77×768) is the U-Net's cross-attention context, and the pooled output (768) is used for similarity checks. All caption embeddings are cached.
- **Sanity checks:** same-image vs. different-image caption similarity, and CLIP text-to-image retrieval Recall@K.
- **Diffusion:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (Hugging Face Diffusers, fp16), with 6 swappable schedulers and classifier-free guidance. Five test prompts run with fixed seeds. A check confirms that embeddings from our own encoder condition the U-Net the same way as the built-in prompt path.

Pipeline: `text prompt → CLIP tokenizer → CLIP text encoder → 77×768 embeddings → U-Net + DDIM scheduler (classifier-free guidance) → VAE decoder → 512×512 image`

### Results

| Check | Result |
|---|---|
| Caption cosine similarity, same image vs. different images | 0.656 vs. 0.234 (pairwise AUC 0.985) |
| CLIP text-to-image Recall@1 / @5 / @10 (1,000 images) | 54.9% / 81.1% / 89.7% (chance 0.1% / 0.5% / 1%) |
| Our embeddings vs. SD's built-in encoding | identical (max abs diff 0.0), pixel-identical images |

### Five test runs

SD v1.5, DDIM, 30 steps, guidance 7.5, 512×512, fp16 on a Colab Tesla T4 (6.7 s/image). Metadata: [`metadata.json`](outputs/milestone1/results/samples/metadata.json).

| Seed | Prompt | Image | Observation |
|---|---|---|---|
| 0 | A man riding a bicycle down a city street. | <img src="outputs/milestone1/results/samples/sample_00.png" width="180"> | correct and photorealistic |
| 1 | A plate of pasta with tomatoes and basil on a wooden table. | <img src="outputs/milestone1/results/samples/sample_01.png" width="180"> | all four objects present |
| 2 | Two dogs playing with a frisbee in a grassy park. | <img src="outputs/milestone1/results/samples/sample_02.png" width="180"> | two dogs, but the frisbee is missing |
| 3 | A red double-decker bus parked next to a blue car. | <img src="outputs/milestone1/results/samples/sample_03.png" width="180"> | no blue car: the blue ends up on a second bus |
| 4 | A cat sitting on a windowsill watching the rain at sunset. | <img src="outputs/milestone1/results/samples/sample_04.png" width="180"> | cat and rain are right; "sunset" is ignored |

Single-subject prompts work well. Quality drops as prompts add objects and attributes (a missing object, a color on the wrong object, a dropped third concept), a known weakness of CLIP-conditioned diffusion on compositional prompts. Milestone 2 tests guidance and scheduler settings against it. Small faces, hands and any text in the image are also unreliable at 512×512.

---

## Setup

A GPU is needed. A Colab T4 is enough: SD v1.5 in fp16 uses about 4 GB and takes about 6.7 s per 512×512 image at 30 steps (DDIM, attention slicing on). No Hugging Face token is needed: CLIP and SD v1.5 are public.

**Google Colab (recommended):**

1. Open [`notebooks/milestone1_colab.ipynb`](notebooks/milestone1_colab.ipynb) in Colab (*File → Open notebook → GitHub*, paste the repository URL).
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*, and allow Google Drive access when asked. The notebook clones this repository, installs `requirements.txt`, downloads COCO (about 1 GB, stored once in `MyDrive/IE7615_Project2/data`) and runs scripts 01 to 04.
4. The outputs are zipped to `MyDrive/IE7615_Project2/milestone1_outputs.zip`. To update the repository, unzip it at the repository root (it contains `outputs/milestone1/`) and commit.

**University GPU / Linux:**

```bash
git clone https://github.com/anshuman-dataverse/text-to-image-generation.git
cd text-to-image-generation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the scripts from the repository root:

```bash
python scripts/milestone1/01_prepare_data.py      # ~1.2 GB download -> data/processed/
python scripts/milestone1/02_encode_captions.py   # -> data/processed/embeddings_clip-vit-large-patch14.pt
python scripts/milestone1/03_embedding_checks.py  # -> outputs/milestone1/results/embedding_checks.json
python scripts/milestone1/04_sample_prompts.py    # -> outputs/milestone1/results/samples/
```

Options: `01_prepare_data.py --num-images 1000`, `02_encode_captions.py --encoder bert-base-uncased --kind bert`, `04_sample_prompts.py --scheduler dpmpp --steps 25 --guidance 5`. Script 01 needs no GPU, so the dataset step can be checked on any machine.

The report PDFs are built from the Markdown with `docs/build/build_pdfs.sh` (pandoc, Google Chrome and poppler).

---

## Milestone 2: baseline generation, guidance, scheduler and noise-schedule sweeps

Four experiments on COCO captions from the Milestone 1 pair manifest. Prompt *i* uses seed *i* in every experiment, so only the varied setting changes. Every image is scored with CLIP score (ViT-L/14, 100 · max(cos, 0)) against its caption.

| Exp. | Script | Varies | Prompts × seeds | Measures |
|---|---|---|---|---|
| 1 | `01_baseline.py` | nothing (DDIM, 30 steps, w = 7.5) | 200 × 1 | CLIP score, vs. the real COCO photo |
| 2 | `02_guidance_sweep.py` | w ∈ {1, 3, 5, 7.5, 10, 15} | 32 × 2 | CLIP score, seed diversity, saturation |
| 3 | `03_scheduler_sweep.py` | DDIM, DDPM, PNDM, Euler, Euler-a, DPM++ × {10, 25, 50} steps | 24 × 1 | CLIP score, s/image, convergence to 50 steps |
| 4 | `04_noise_schedule.py` | Euler noise schedule: leading (SD default), linspace, trailing, Karras × {10, 25} steps | 24 × 1 | CLIP score, distance to the 50-step image, σ sequence |

**Run:** open [`notebooks/milestone2_colab.ipynb`](notebooks/milestone2_colab.ipynb) in Colab with a T4 GPU and *Run all* (about 2 hours). Generated images go to `MyDrive/IE7615_Project2/milestone2_outputs` and are skipped if already there, so a disconnected session resumes. Results, figures and logs are zipped to `MyDrive/IE7615_Project2/milestone2_outputs.zip`; unzip it at the repository root and commit.

**Report:** [`docs/milestone2/Milestone2_Report.pdf`](docs/milestone2/Milestone2_Report.pdf). The executed run with all outputs is [`notebooks/milestone2_colab_executed.ipynb`](notebooks/milestone2_colab_executed.ipynb).

Locally: `python scripts/milestone2/01_baseline.py` (and 02, 03, 04). `--n` sets the number of prompts and `--score-only` re-scores existing images without a GPU run. Settings are in `configs/milestone2.yaml`.

---

## Milestone 3: evaluation and sensitivity analysis

Every image is scored with FID and KID (Inception-v3, against 4,000 COCO photos that are never prompts), Inception Score, CLIP score, and object recall: the share of the COCO objects named in the caption that an open-vocabulary detector (OWLv2) finds in the image. The real photos of the prompt captions are scored the same way at the same sample size, which gives the best reachable FID at that size. Defaults: SD v1.5, DPM-Solver++, 20 steps, w = 7.5; caption *i* uses seed *i* as in Milestone 2.

| Exp. | Script | Varies | Captions | New images |
|---|---|---|---|---|
| 0 | `01_real_reference.py` | real photos only (reference set, detector check, FID cross-check with torchmetrics) | 1,000 + 4,000 | 0 |
| 1 | `02_main_eval.py` | nothing: SD v1.5 defaults | 1,000 | 1,000 |
| 2 | `03_guidance_sensitivity.py` | w ∈ {1, 2, 3, 5, 7.5, 10} | 500 | 2,500 |
| 3 | `04_train_bert_adapter.py`, `05_embedding_choice.py` | CLIP last / penultimate layer, CLIP sentence vector only, BERT raw, BERT + trained adapter | 300 | 1,200 |
| 4 | `06_model_comparison.py` | SD v1.4, SD v1.5, SD v2.1-base | 500 | 1,000 |

**Run:** open [`notebooks/milestone3_colab.ipynb`](notebooks/milestone3_colab.ipynb) in Colab with a T4 GPU and *Run all* (about 5 GPU hours for 5,700 images; it resumes after a disconnect). Images, feature caches and the adapter go to `MyDrive/IE7615_Project2/milestone3_outputs`; results, figures and logs are zipped to `MyDrive/IE7615_Project2/milestone3_outputs.zip`.

**Sample sizes:** 5,700 generated images (300 to 1,000 per configuration) and 5,000 real COCO photos (4,000 as the FID/KID reference set, 1,000 as the real-photo row). Why this is enough for comparing settings, though not for matching published FID-30k values, is checked from the cached features in `src/t2i/sample_size.py` (FID and KID at n = 100 to 1,000, FID extrapolated to infinite n, ranking stability) and explained in Section 2.3 of the report.

**Live demo:** [`notebooks/demo_live_prompts.ipynb`](notebooks/demo_live_prompts.ipynb) generates images for any prompt, with the CLIP score and the detected COCO objects of each image, and compares guidance scales, models and text embeddings on the same prompt. SD's safety checker is on in this notebook.

**Report (draft, methods and results):** [`docs/milestone3/Milestone3_Report.md`](docs/milestone3/Milestone3_Report.md).

Locally: `python scripts/milestone3/02_main_eval.py` (and the others). `--n` sets the number of captions and `--score-only` re-scores existing images. Settings are in `configs/milestone3.yaml`; `M3_CONFIG=<file>` points the scripts at another config for quick tests.


---

## Final: report, gallery and demo

**Report:** [`docs/final/Final_Report.pdf`](docs/final/Final_Report.pdf), IEEE conference format, built from [`docs/final/Final_Report.tex`](docs/final/Final_Report.tex) with `pdflatex Final_Report.tex` (run twice) in `docs/final/`. It covers background and related work, method, experimental setup, results, discussion, ethical reflection and conclusions.

**Main findings:**

1. CLIP score rewards the overall look of an image but does not catch dropped objects, so alignment has to be checked object by object.
2. Guidance is the setting that matters most. w = 3 to 5 balances realism and alignment better than the common default of 7.5.
3. The U-Net only works with the text-embedding space it was trained on. Raw BERT embeddings fail, while a small adapter trained on text alone recovers most of the quality.
4. SD v2.1-base, with its larger OpenCLIP text encoder, draws the named objects as often as they appear in real photos.

**Gallery:** [`docs/final/Gallery.md`](docs/final/Gallery.md) shows 82 generated images, picked automatically from the Milestone 3 per-image scores (`scripts/final/01_select_gallery.py`):

- SD v1.5 and SD v2.1-base at their best,
- the same captions across guidance scales, text embeddings and models,
- failure cases, each next to the real COCO photo.

The images come from Google Drive through [`notebooks/final_gallery_colab.ipynb`](notebooks/final_gallery_colab.ipynb) (`02_export_gallery.py`). The figures are built locally with `03_report_figures.py` and `04_gallery_figures.py`, which need only Pillow, NumPy and Matplotlib.

**Live demo:** [`notebooks/demo_live_prompts.ipynb`](notebooks/demo_live_prompts.ipynb) on a Colab T4.

**Web demo:** [`notebooks/web_demo_colab.ipynb`](notebooks/web_demo_colab.ipynb) starts a Gradio page (`src/t2i/web_demo.py`) on the Colab T4 and prints a public link, so anyone can type a prompt from their own browser. Each image is shown with its CLIP score and the COCO objects found. The safety checker is on.
