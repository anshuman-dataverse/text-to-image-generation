# Milestone 3: Evaluation and Sensitivity Analysis (Draft: Methods and Results)

## From Words to Worlds: Text-to-Image Generation with Transformers and Diffusion

IE 7615 Generative Project, Fall 2026, Northeastern University\
Submitted December 4, 2026

**Group 1**

| Name | NUID |
|---|---|
| Anshuman Singh | 002590892 |
| Rohan Prakash Krishna Prakash | 002317798 |
| Sree Ramya Pasala | 002301508 |

GitHub repository: <https://github.com/anshuman-dataverse/text-to-image-generation>. The Milestone 3 scripts are in `scripts/milestone3/`, the evaluation code in `src/t2i/evaluation.py`, `src/t2i/text_variants.py` and `src/t2i/eval_plots.py`, the settings in `configs/milestone3.yaml`, and the results, figures and logs in `outputs/milestone3/`. File names such as `results/guidance_summary.json` are relative to that folder. The evaluation notebook is [notebooks/milestone3_colab.ipynb](../../notebooks/milestone3_colab.ipynb).

> **Draft status.** The Methods section is complete. Results marked TBD are filled in from the Colab run (`results/*.json`, `results/metrics_table.md`).

## 1. Overview

Milestone 2 scored every image with CLIP score only, and found that CLIP score cannot tell whether every object in the caption was drawn, and that it does not measure realism or variety. In this milestone we add distribution-level metrics (FID, KID and Inception Score), an object-level alignment check with an open-vocabulary detector, and a qualitative prompt-against-image comparison. We use them to measure how sensitive the model is to the guidance scale and to the choice of text embedding, and to compare three pre-trained Stable Diffusion models.

| Exp. | Script | Setting varied | Captions | New images |
|---|---|---|---|---|
| 0 | `01_real_reference.py` | none: real COCO photos (reference set, real-photo row, detector check) | 1,000 + 4,000 | 0 |
| 1 | `02_main_eval.py` | none: SD v1.5, DPM-Solver++ 20 steps, w = 7.5 | 1,000 | 1,000 |
| 2 | `03_guidance_sensitivity.py` | w ∈ {1, 2, 3, 5, 7.5, 10} | 500 | 2,500 |
| 3 | `04_train_bert_adapter.py`, `05_embedding_choice.py` | text embedding given to the U-Net (5 variants) | 300 | 1,200 |
| 4 | `06_model_comparison.py` | SD v1.4, SD v1.5, SD v2.1-base | 500 | 1,000 |

## 2. Methods

### 2.1 Generation setup

All images are 512×512, generated in half precision on a Colab T4 with batch size 4. Based on Milestone 2, where DPM-Solver++ at 25 steps was within 12/255 of its 50-step image and no scheduler or step count changed CLIP score, we use DPM-Solver++ with 20 steps and w = 7.5 unless the experiment varies them. The prompts are the same seeded shuffle of the 5,000 Milestone 1 image-caption pairs used in Milestone 2, so caption *i* and its seed *i* are the same as in Milestone 2. Every experiment uses a prefix of this list (the first 300, 500 or 1,000 captions), and the default configuration is generated only once and reused: the w = 7.5 point of the guidance sweep, the CLIP variant of the embedding experiment and the SD v1.5 model of the model comparison are the first 500 or 300 images of Experiment 1. Two images of the same caption in different configurations therefore start from the same noise and differ only in the setting being tested.

### 2.2 Real reference set

The 5,000 COCO val2017 photos are split by the same shuffle into two disjoint parts:

- **Reference set:** positions 1,000 to 4,999 (4,000 photos). FID and KID compare every image set against these photos. None of their captions is ever used as a prompt.
- **Real-photo row:** positions 0 to 999, the photos whose captions are the prompts. They are scored exactly like a generated set (FID, KID, IS, CLIP score, object recall) at the same sample size.

FID is biased upward for small samples, so a set of 500 real photos already has an FID well above zero against the reference set. The real-photo row gives this floor at every sample size we use. All FID values are compared only at equal *n*, and next to the real-photo value for that *n*. Real photos are the 512×512 center crops from Milestone 1 (JPEG); generated images are PNG.

### 2.3 Quantitative metrics

Each image passes once through Inception-v3, CLIP ViT-L/14 and the detector. The outputs are cached per image, so any prefix of a set can be scored without recomputing.

- **FID** (Heusel et al., 2017). Fréchet distance between Gaussians fitted to the 2,048-d Inception pool features of the generated set and of the reference set. We use torchmetrics' Inception-v3 weights and resizing (the `inception-v3-compat` network of torch-fidelity), and compute the distance ourselves from cached features in float64. On 200 against 1,000 real photos our value agrees with torchmetrics' `FrechetInceptionDistance` to TBD decimal places (`results/real_reference.json`). Lower is better.
- **KID** (Bińkowski et al., 2018). Unbiased squared MMD between the same features with the cubic polynomial kernel, averaged over 100 random subsets of 100 images (mean ± standard deviation, reported ×1000). Unlike FID it has no small-sample bias, so it is the more reliable comparison at n = 300 and 500. Lower is better.
- **Inception Score** (Salimans et al., 2016). exp(E KL(p(y|x) ‖ p(y))) from the Inception logits, mean ± standard deviation over 10 splits. It rewards images that Inception classifies confidently and a varied mix of classes, and does not use the caption or the real photos. Higher is better, but real COCO photos also score modestly because many show several objects.
- **CLIP score** (Hessel et al., 2021). 100 · max(cos(image, caption), 0) with CLIP ViT-L/14, as in Milestone 2. Mean ± 95% CI over captions.
- **Object recall.** For each caption we list the COCO categories it names, using a dictionary of the 80 category names, their synonyms and plurals (`src/t2i/evaluation.py`; for example "man", "women" and "skier" map to *person*, "sofa" to *couch*, and "teddy bear" is not also counted as *bear*). An open-vocabulary detector, OWLv2 (`google/owlv2-base-patch16-ensemble`, Minderer et al., 2023), scores every image against the text query "a photo of a {category}" for all 80 categories (with the plainer words captions use for eight of them, e.g. "table" for *dining table* and "plant" for *potted plant*), and an object counts as present when its highest box score is at least 0.15. Object recall is the fraction of the caption's objects found, averaged over captions that name at least one object; we also report it for captions naming two or more objects, which is where Milestone 2 saw most failures. Higher is better.

**Checking the detector.** On real photos the objects in the caption are almost always present, so the recall of the detector on real photos with their own caption is its ceiling, and the recall on real photos paired with another photo's caption is its false-positive level. `01_real_reference.py` measures both at thresholds from 0.05 to 0.5 (Figure 1). The threshold 0.15 was fixed from this check on real photos only, before any generated image was scored: in a first check on 60 photos, recall with the own caption was 0.94 at 0.15 and 0.83 at 0.2 (most *person* scores lie between 0.20 and 0.26), against 0.16 and 0.07 with another photo's caption. Recall at 0.1, 0.2 and 0.3 is also stored for every set (`obj_recall_at` in the summaries) to show that conclusions do not depend on the threshold.

All comparisons between configurations use paired differences over the same captions and seeds (mean ± 95% CI), as in Milestone 2.

### 2.4 Qualitative alignment

For the prompt-against-image comparison we show, for each caption, the real photo and the generated image with the caption's objects marked as found (✓) or missed (✗) by the detector and the CLIP score (Figures 2 and 3). Figure 2 shows the first eight captions that name at least two objects, with no selection. Figure 3 shows the eight multi-object captions with the lowest object recall among those whose real photo shows every object. We read each figure and describe the errors in Section 3.2.

### 2.5 Parameter sensitivity: guidance scale

Experiment 2 repeats the guidance sweep of Milestone 2 at w ∈ {1, 2, 3, 5, 7.5, 10} on 500 captions with the full set of metrics. w = 1 is the conditional model without classifier-free guidance. We add w = 2 because FID is usually lowest at small guidance scales, and drop w = 15, which in Milestone 2 only added saturation.

### 2.6 Parameter sensitivity: embedding choice

The SD v1.5 U-Net was trained to cross-attend to the 77×768 last-layer output of the CLIP ViT-L/14 text encoder. Experiment 3 keeps the U-Net, sampler, seeds and guidance fixed and changes only this embedding (`src/t2i/text_variants.py`):

| Variant | Embedding given to the U-Net | Question |
|---|---|---|
| `clip` | CLIP last layer (the default) | reference |
| `clip_penultimate` | CLIP second-to-last layer, through CLIP's final layer norm ("CLIP skip") | does an earlier, less CLIP-specific layer change the images? |
| `clip_pooled` | every position after the start token replaced by the end-of-text (sentence) vector | does the U-Net need per-word embeddings, or is a sentence summary enough? |
| `bert_raw` | BERT-base last layer, padded to 77 tokens | is any 768-d Transformer encoder enough? |
| `bert_adapter` | BERT-base followed by a trained adapter that maps it into CLIP's space | can BERT replace CLIP with a small learned mapping? |

The unconditional branch of guidance uses the same variant applied to the empty caption. BERT and CLIP have the same width (768) but unrelated embedding spaces, so `bert_raw` tests what happens when the embedding is out of distribution for the U-Net.

**BERT-to-CLIP adapter.** A 4-layer Transformer decoder (d = 768, 8 heads, TBD M parameters) with 77 learned query vectors cross-attends to BERT's token states and is projected to CLIP's width. It is trained to predict the CLIP output of the same caption with mean squared error, after normalizing each position and dimension of the target by its mean and standard deviation. The start-token position is the same vector for every caption and is copied. BERT, CLIP and the U-Net stay frozen. The training captions are the roughly 20,000 cleaned captions of the COCO images that are not prompt images (all five captions of each of the 1,000 prompt images are excluded), with 200 images held out for validation; 15 epochs, AdamW, learning rate 3·10⁻⁴ with warm-up and cosine decay, batch 128. We report validation loss and the cosine similarity between the predicted and true CLIP embeddings.

For every variant we also record the cosine similarity of its token embeddings to the default CLIP embedding of the same caption, a direct measure of how far the U-Net's input moves.

### 2.7 Model comparison

Experiment 4 runs three pre-trained models with the same 500 captions, seeds, sampler, step count and guidance scale:

| Model | Hugging Face ID | Text encoder | Difference from SD v1.5 |
|---|---|---|---|
| SD v1.4 | `CompVis/stable-diffusion-v1-4` | CLIP ViT-L/14 | same architecture, shorter fine-tuning at 512 px |
| SD v1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | CLIP ViT-L/14 | the model used everywhere else |
| SD v2.1-base | `sd2-community/stable-diffusion-2-1-base` (mirror of `stabilityai/stable-diffusion-2-1-base`) | OpenCLIP ViT-H/14 (1024-d) | new text encoder, U-Net trained from scratch on a filtered LAION subset |

SD v2.1-base also extends the embedding experiment: it is the only model with a different text encoder that was trained together with its U-Net.

## 3. Results

### 3.1 Quantitative metrics (Experiment 1)

![Figure 1. Detector check on real COCO photos: object recall with the photo's own caption and with another photo's caption, against the score threshold.](../../outputs/milestone3/figures/detector_calibration.png)

Table 1. SD v1.5 (DPM-Solver++, 20 steps, w = 7.5) against the real photos of the same captions (`results/main_eval_summary.json`). KID and IS: mean ± std; CLIP and object recall: mean ± 95% CI.

| n | Images | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | Recall, ≥ 2 objects ↑ |
|---|---|---|---|---|---|---|---|
| 300 | real photos | TBD | TBD | TBD | TBD | TBD | TBD |
| 300 | SD v1.5 | TBD | TBD | TBD | TBD | TBD | TBD |
| 500 | real photos | TBD | TBD | TBD | TBD | TBD | TBD |
| 500 | SD v1.5 | TBD | TBD | TBD | TBD | TBD | TBD |
| 1,000 | real photos | TBD | TBD | TBD | TBD | TBD | TBD |
| 1,000 | SD v1.5 | TBD | TBD | TBD | TBD | TBD | TBD |

TBD: interpretation of the gap to the real-photo floor, how FID changes with n, and the paired comparison with the real photo of each caption.

### 3.2 Prompt-image alignment

![Figure 2. Real photo (top) and SD v1.5 image (bottom) for the first eight captions that name at least two COCO objects. Green: objects the detector finds; red: missed.](../../outputs/milestone3/figures/main_alignment_gallery.png)

![Figure 3. The multi-object captions with the lowest object recall among those whose real photo shows every object.](../../outputs/milestone3/figures/main_failures.png)

![Figure 4. Object recall per COCO category (categories named in at least 15 captions), real photos against SD v1.5.](../../outputs/milestone3/figures/main_category_recall.png)

![Figure 5. CLIP score of SD v1.5 images grouped by the fraction of the caption's objects found (captions naming two or more objects).](../../outputs/milestone3/figures/main_clip_vs_objects.png)

TBD: description of Figures 2 and 3 (which objects are dropped, counting and spatial errors), which categories are hardest (Figure 4), and whether CLIP score separates images that miss an object from images that do not (Figure 5).

### 3.3 Guidance scale sensitivity (Experiment 2)

Table 2. Guidance sweep on 500 captions (`results/guidance_summary.json`). The last two columns are paired differences from w = 7.5.

| w | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs 7.5 | ΔRecall vs 7.5 |
|---|---|---|---|---|---|---|---|
| real photos | TBD | TBD | TBD | TBD | TBD | | |
| 1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 2 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 3 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 7.5 | TBD | TBD | TBD | TBD | TBD | 0 | 0 |
| 10 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

![Figure 6. FID, KID, Inception Score, CLIP score and object recall against the guidance scale (500 captions). Dashed: real photos.](../../outputs/milestone3/figures/guidance_metrics.png)

![Figure 7. FID against CLIP score as w changes.](../../outputs/milestone3/figures/guidance_tradeoff.png)

![Figure 8. The same caption and seed at each guidance scale.](../../outputs/milestone3/figures/guidance_grid.png)

TBD: where FID is lowest, where CLIP score and object recall level off, and the realism-alignment trade-off.

### 3.4 Embedding choice (Experiment 3)

![Figure 9. BERT-to-CLIP adapter training: loss and validation cosine similarity to CLIP's output.](../../outputs/milestone3/figures/adapter_training.png)

Table 3. Text embedding given to the SD v1.5 U-Net, 300 captions (`results/embedding_summary.json`). "Cos. to CLIP" is the mean cosine similarity of the token embeddings to the default CLIP embedding.

| Variant | Cos. to CLIP | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs default |
|---|---|---|---|---|---|---|---|
| real photos | | TBD | TBD | TBD | TBD | TBD | |
| CLIP last layer (default) | 1.000 | TBD | TBD | TBD | TBD | TBD | 0 |
| CLIP penultimate layer | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| CLIP sentence vector only | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| BERT, no adapter | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| BERT + adapter | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

![Figure 10. Metrics for each text embedding (300 captions).](../../outputs/milestone3/figures/embedding_metrics.png)

![Figure 11. The same caption and seed with each text embedding.](../../outputs/milestone3/figures/embedding_grid.png)

TBD.

### 3.5 Model comparison (Experiment 4)

Table 4. Three models with the same captions, seeds and sampler, 500 captions (`results/models_summary.json`).

| Model | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs v1.5 | s / image |
|---|---|---|---|---|---|---|---|
| real photos | TBD | TBD | TBD | TBD | TBD | | |
| SD v1.4 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SD v1.5 | TBD | TBD | TBD | TBD | TBD | 0 | TBD |
| SD v2.1-base | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

![Figure 12. Metrics for each model (500 captions).](../../outputs/milestone3/figures/models_metrics.png)

![Figure 13. Object recall per category for each model.](../../outputs/milestone3/figures/models_category_recall.png)

![Figure 14. The same caption and seed with each model, next to the real photo.](../../outputs/milestone3/figures/models_grid.png)

![Figure 15. All guidance scales and models in the FID–CLIP plane.](../../outputs/milestone3/figures/overview_tradeoff.png)

TBD.

### 3.6 Summary table

`results/metrics_table.md` lists every configuration at the sample size of its experiment, and `results/metrics_common_n.md` scores every image set again on the first 300 captions, the size all sets share, so that all rows can be compared directly. TBD: copy the final table here.

## References

- Heusel et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. NeurIPS.
- Bińkowski et al. (2018). Demystifying MMD GANs. ICLR.
- Salimans et al. (2016). Improved techniques for training GANs. NeurIPS.
- Hessel et al. (2021). CLIPScore: a reference-free evaluation metric for image captioning. EMNLP.
- Minderer, Gritsenko and Houlsby (2023). Scaling open-vocabulary object detection. NeurIPS.
- Ho and Salimans (2022). Classifier-free diffusion guidance. arXiv:2207.12598.
- Rombach et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR.
- Lu et al. (2022). DPM-Solver++: fast solver for guided sampling of diffusion probabilistic models. arXiv:2211.01095.
