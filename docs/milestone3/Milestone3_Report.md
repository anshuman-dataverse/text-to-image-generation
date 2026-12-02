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

GitHub repository: <https://github.com/anshuman-dataverse/text-to-image-generation>. The Milestone 3 scripts are in `scripts/milestone3/`, the evaluation code in `src/t2i/evaluation.py`, `src/t2i/text_variants.py` and `src/t2i/eval_plots.py`, the settings in `configs/milestone3.yaml`, and the results, figures and logs in `outputs/milestone3/`. File names such as `results/guidance_summary.json` are relative to that folder. **Evaluation notebook:** <https://github.com/anshuman-dataverse/text-to-image-generation/blob/main/notebooks/milestone3_colab.ipynb> (it runs every script and shows every table and figure of this report). The run used for this report, with all its outputs, is <https://github.com/anshuman-dataverse/text-to-image-generation/blob/main/notebooks/milestone3_colab_executed.ipynb>.

> **Draft status.** This is the draft of the Methods and Results sections for the final report. All numbers come from one Colab run on a T4 (`results/*.json`, `logs/*.log`).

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

### 2.3 Number of images and why it is enough

| Experiment | Generated images | Real images |
|---|---|---|
| FID/KID reference set | | 4,000 (shuffle positions 1,000 to 4,999) |
| 1. SD v1.5 defaults | 1,000, scored at n = 300, 500 and 1,000 | 1,000 prompt photos, scored at the same n |
| 2. Guidance scale | 500 per scale × 6 scales (2,500 new; w = 7.5 reused) | 500 prompt photos |
| 3. Embedding choice | 300 per variant × 5 variants (1,200 new) | 300 prompt photos |
| 4. Model comparison | 500 per model × 3 models (1,000 new) | 500 prompt photos |
| Total | 5,700 new images | 5,000 (all of COCO val2017) |

FID is unreliable on small samples for two reasons. Its estimator is biased upward, with a bias that falls roughly as 1/n (Chong and Forsyth, 2020), and with 2,048-dimensional Inception features the covariance of fewer than 2,048 images is rank-deficient. Published results use 10,000 or 30,000 images. At 3.1 s per image on a free Colab T4, 30,000 images for a single configuration would take about 26 GPU hours, so we cannot match that. We therefore do not compare our FID values with published ones, and we make the comparisons between our own settings reliable in five ways:

1. **Reference set larger than the feature dimension.** The 4,000 reference photos are more than 2,048, so the reference covariance has full rank. It is the same set for every comparison, and it is all of COCO val2017 that is not used as a prompt.
2. **Equal n and a real-photo floor.** FID values are compared only at the same n, and each is shown next to the FID of real photos at that n (Section 2.2). The quantity we interpret is the gap between generated and real at equal n, not the absolute value.
3. **KID next to FID.** KID is unbiased, so its value does not depend on n, and it has a standard deviation over 100 subsets. Every conclusion we draw from FID is checked against KID.
4. **Sample-size check** (`src/t2i/sample_size.py`, run by `07_summary_tables.py` from the cached features, Table 2 and Figure 2). For the real photos and SD v1.5 we compute FID and KID at n = 100, 200, 300, 500, 750 and 1,000, with 5 random subsets per n, and fit FID(n) = FID∞ + a/n for n ≥ 200 to extrapolate the value at infinite n. We also recompute the FID of SD v1.5 against reference sets of 1,000 to 4,000 photos.
5. **Ranking stability.** The FID of every guidance scale is computed on the first 300 and on all 500 captions. We check that the order of the scales, and the scale with the lowest FID, are the same.

We consider n enough for a comparison when the order of the settings does not change between the smaller and the full n, and when the difference between two settings is larger than the spread of FID between random subsets of the same size.

### 2.4 Quantitative metrics

Each image passes once through Inception-v3, CLIP ViT-L/14 and the detector. The outputs are cached per image, so any prefix of a set can be scored without recomputing.

- **FID** (Heusel et al., 2017). Fréchet distance between Gaussians fitted to the 2,048-d Inception pool features of the generated set and of the reference set. We use torchmetrics' Inception-v3 weights and resizing (the `inception-v3-compat` network of torch-fidelity), and compute the distance ourselves from cached features in float64. On 200 against 1,000 real photos our value agrees with torchmetrics' `FrechetInceptionDistance` to four decimal places, 134.6809 against 134.6808 (`results/real_reference.json`). Lower is better.
- **KID** (Bińkowski et al., 2018). Unbiased squared MMD between the same features with the cubic polynomial kernel, averaged over 100 random subsets of 100 images (mean ± standard deviation, reported ×1000). Unlike FID it has no small-sample bias, so it is the more reliable comparison at n = 300 and 500. Lower is better.
- **Inception Score** (Salimans et al., 2016). exp(E KL(p(y|x) ‖ p(y))) from the Inception logits, mean ± standard deviation over 10 splits. It rewards images that Inception classifies confidently and a varied mix of classes, and does not use the caption or the real photos. Higher is better, but real COCO photos also score modestly because many show several objects.
- **CLIP score** (Hessel et al., 2021). 100 · max(cos(image, caption), 0) with CLIP ViT-L/14, as in Milestone 2. Mean ± 95% CI over captions.
- **Object recall.** For each caption we list the COCO categories it names, using a dictionary of the 80 category names, their synonyms and plurals (`src/t2i/evaluation.py`; for example "man", "women" and "skier" map to *person*, "sofa" to *couch*, and "teddy bear" is not also counted as *bear*). An open-vocabulary detector, OWLv2 (`google/owlv2-base-patch16-ensemble`, Minderer et al., 2023), scores every image against the text query "a photo of a {category}" for all 80 categories (with the plainer words captions use for eight of them, e.g. "table" for *dining table* and "plant" for *potted plant*), and an object counts as present when its highest box score is at least 0.15. Object recall is the fraction of the caption's objects found, averaged over captions that name at least one object; we also report it for captions naming two or more objects, which is where Milestone 2 saw most failures. Higher is better.

**Checking the detector.** On real photos the objects in the caption are almost always present, so the recall of the detector on real photos with their own caption is its ceiling, and the recall on real photos paired with another photo's caption is its false-positive level. `01_real_reference.py` measures both at thresholds from 0.05 to 0.5 (Figure 1). The threshold 0.15 was fixed from this check on real photos only, before any generated image was scored: in a first check on 60 photos, recall with the own caption was 0.94 at 0.15 and 0.83 at 0.2 (most *person* scores lie between 0.20 and 0.26), against 0.16 and 0.07 with another photo's caption. Recall at 0.1, 0.2 and 0.3 is also stored for every set (`obj_recall_at` in the summaries) to show that conclusions do not depend on the threshold.

All comparisons between configurations use paired differences over the same captions and seeds (mean ± 95% CI), as in Milestone 2.

### 2.5 Qualitative alignment

For the prompt-against-image comparison we show, for each caption, the real photo and the generated image with the caption's objects marked as found (✓) or missed (✗) by the detector and the CLIP score (Figures 3 and 4). Figure 3 shows the first eight captions that name at least two objects, with no selection. Figure 4 shows the eight multi-object captions with the lowest object recall among those whose real photo shows every object. We read each figure and describe the errors in Section 3.2.

### 2.6 Parameter sensitivity: guidance scale

Experiment 2 repeats the guidance sweep of Milestone 2 at w ∈ {1, 2, 3, 5, 7.5, 10} on 500 captions with the full set of metrics. w = 1 is the conditional model without classifier-free guidance. We add w = 2 because FID is usually lowest at small guidance scales, and drop w = 15, which in Milestone 2 only added saturation.

### 2.7 Parameter sensitivity: embedding choice

The SD v1.5 U-Net was trained to cross-attend to the 77×768 last-layer output of the CLIP ViT-L/14 text encoder. Experiment 3 keeps the U-Net, sampler, seeds and guidance fixed and changes only this embedding (`src/t2i/text_variants.py`):

| Variant | Embedding given to the U-Net | Question |
|---|---|---|
| `clip` | CLIP last layer (the default) | reference |
| `clip_penultimate` | CLIP second-to-last layer, through CLIP's final layer norm ("CLIP skip") | does an earlier, less CLIP-specific layer change the images? |
| `clip_pooled` | every position after the start token replaced by the end-of-text (sentence) vector | does the U-Net need per-word embeddings, or is a sentence summary enough? |
| `bert_raw` | BERT-base last layer, padded to 77 tokens | is any 768-d Transformer encoder enough? |
| `bert_adapter` | BERT-base followed by a trained adapter that maps it into CLIP's space | can BERT replace CLIP with a small learned mapping? |

The unconditional branch of guidance uses the same variant applied to the empty caption. BERT and CLIP have the same width (768) but unrelated embedding spaces, so `bert_raw` tests what happens when the embedding is out of distribution for the U-Net.

**BERT-to-CLIP adapter.** A 4-layer Transformer decoder (d = 768, 8 heads, 39.0M parameters) with 77 learned query vectors cross-attends to BERT's token states and is projected to CLIP's width. It is trained to predict the CLIP output of the same caption with mean squared error, after normalizing each position and dimension of the target by its mean and standard deviation. The start-token position is the same vector for every caption and is copied. BERT, CLIP and the U-Net stay frozen. The training captions are the roughly 20,000 cleaned captions of the COCO images that are not prompt images (all five captions of each of the 1,000 prompt images are excluded), with 200 images held out for validation; 15 epochs, AdamW, learning rate 3·10⁻⁴ with warm-up and cosine decay, batch 128. We report validation loss and the cosine similarity between the predicted and true CLIP embeddings.

**No fine-tuning, and FID on images not used for training.** No part of Stable Diffusion is fine-tuned in this project. The adapter is the only module we train, and it is trained on caption text only: it never sees an image. The captions of the 1,000 prompt images are excluded from its training data. The 4,000 reference photos used for FID and KID are not used to train any model; the adapter sees their captions but never the photos. FID is therefore always computed against photos that played no part in training.

**Why CLIP is the main text encoder.** SD v1.4 and v1.5 were trained with the CLIP ViT-L/14 text encoder, so their U-Net only understands its 77×768 output. This is why every experiment except this one uses it. We compare it with two other encoders: BERT-base, the optional comparison suggested in the brief, with and without the adapter; and the built-in encoder of another model, OpenCLIP ViT-H/14 in SD v2.1-base (Section 2.8).

For every variant we also record the cosine similarity of its token embeddings to the default CLIP embedding of the same caption, a direct measure of how far the U-Net's input moves.

### 2.8 Model comparison

Experiment 4 runs three pre-trained models with the same 500 captions, seeds, sampler, step count and guidance scale:

| Model | Hugging Face ID | Text encoder | Difference from SD v1.5 |
|---|---|---|---|
| SD v1.4 | `CompVis/stable-diffusion-v1-4` | CLIP ViT-L/14 | same architecture, shorter fine-tuning at 512 px |
| SD v1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | CLIP ViT-L/14 | the model used everywhere else |
| SD v2.1-base | `sd2-community/stable-diffusion-2-1-base` (mirror of `stabilityai/stable-diffusion-2-1-base`) | OpenCLIP ViT-H/14 (1024-d) | new text encoder, U-Net trained from scratch on a filtered LAION subset |

SD v2.1-base also extends the embedding experiment: it is the only model with a different text encoder that was trained together with its U-Net. The brief asks for two models or two configurations of the same model; we compare three models here, and several configurations of SD v1.5 in Experiments 2 and 3.

## 3. Results

### 3.1 Quantitative metrics (Experiment 1)

![Detector check on real COCO photos: object recall with the photo's own caption and with another photo's caption, against the score threshold.](../../outputs/milestone3/figures/detector_calibration.png)

On all 1,000 prompt photos the detector check confirms the threshold chosen on 60 photos (Figure 1). At 0.15, recall is 0.935 with the photo's own caption and 0.163 with another photo's caption. At 0.2 these are 0.818 and 0.107. The detector therefore separates present from absent objects well, but it is not perfect: 6.5% of the objects named in a real photo's caption are missed, and about one in six absent objects is "found". This is why every object recall below is read next to the real-photo value.

Table 1. SD v1.5 (DPM-Solver++, 20 steps, w = 7.5) against the real photos of the same captions (`results/main_eval_summary.json`). KID and IS: mean ± std; CLIP and object recall: mean ± 95% CI.

| n | Images | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | Recall, ≥ 2 objects ↑ |
|---|---|---|---|---|---|---|---|
| 300 | real photos | 103.03 | 0.03 ± 1.00 | 13.57 ± 1.27 | 25.84 ± 0.44 | 0.933 ± 0.024 | 0.896 ± 0.037 |
| 300 | SD v1.5 | 110.53 | 5.89 ± 2.19 | 12.80 ± 2.14 | 26.86 ± 0.38 | 0.899 ± 0.029 | 0.851 ± 0.041 |
| 500 | real photos | 73.70 | −0.12 ± 1.09 | 17.85 ± 1.96 | 25.75 ± 0.34 | 0.933 ± 0.018 | 0.897 ± 0.028 |
| 500 | SD v1.5 | 84.09 | 5.59 ± 2.55 | 16.88 ± 1.87 | 26.76 ± 0.28 | 0.892 ± 0.023 | 0.847 ± 0.032 |
| 1,000 | real photos | 42.96 | 0.00 ± 1.31 | 23.53 ± 1.81 | 25.67 ± 0.23 | 0.935 ± 0.013 | 0.897 ± 0.020 |
| 1,000 | SD v1.5 | 53.91 | 5.74 ± 2.58 | 22.32 ± 1.59 | 26.76 ± 0.20 | 0.896 ± 0.017 | 0.858 ± 0.023 |

**Realism.** The FID of SD v1.5 falls from 110.5 to 53.9 as n goes from 300 to 1,000, but so does the FID of the real photos, from 103.0 to 43.0. Absolute FID at these sizes is mostly sample-size bias. The gap to the real photos is 7.5, 10.4 and 11.0 at n = 300, 500 and 1,000. KID, which is unbiased, gives the same picture without the dependence on n: real photos are at 0 (as they should be, since they come from the same distribution as the reference set) and SD v1.5 is at 5.6 to 5.9 ×10⁻³ at every n, several standard deviations above 0. The generated images are therefore measurably different from COCO photos. Figures 3 and 4 show how: they are more centred, closer, brighter and more like stock photographs than the cluttered amateur photos of COCO, and their mean saturation is 0.349 against 0.322. Inception Score is close to that of the real photos (22.3 against 23.5 at n = 1,000). Like FID it grows with n, so it is only compared at equal n.

**Alignment.** Paired over the same 1,000 captions, SD v1.5 images have a *higher* CLIP score than the real photo of the same caption (+1.09 ± 0.24), but a lower object recall (−0.039 ± 0.020 over 894 captions). The recall gap is larger for captions with two or more objects (0.858 against 0.897). CLIP score rewards images that look like the caption as a whole. A generated image is a clean, central depiction of the main subject, while a COCO photo is a real scene that the caption describes only in part. Object recall checks each object separately and shows that the generated image is more often missing one. 83% of the generated images contain every object of their caption, against 88% of the real photos.

**Is the number of images enough?** Table 2 and Figure 2 give the sample-size check of Section 2.3 (`results/sample_size.json`).

Table 2. Sample-size check: FID (mean ± std over 5 random subsets) and KID ×1000 at each n, FID extrapolated to n → ∞, and the FID of SD v1.5 (n = 1,000) against reference sets of different sizes.

| n | FID, real | FID, SD v1.5 | FID gap | KID ×1000, real | KID ×1000, SD v1.5 |
|---|---|---|---|---|---|
| 100 | 179.3 ± 2.3 | 184.0 ± 2.8 | 4.7 | 0.10 | 4.65 |
| 200 | 131.5 ± 3.3 | 137.3 ± 1.6 | 5.8 | 0.01 | 5.27 |
| 300 | 103.3 ± 1.4 | 111.6 ± 1.4 | 8.3 | 0.04 | 5.39 |
| 500 | 73.5 ± 0.2 | 83.4 ± 0.8 | 9.9 | −0.05 | 5.20 |
| 750 | 54.1 ± 0.2 | 64.6 ± 0.2 | 10.4 | 0.06 | 5.10 |
| 1,000 | 43.0 | 53.9 | 11.0 | 0.01 | 5.81 |
| ∞ (fit a/n, n ≥ 200) | 25.5 | 37.8 | 12.3 | | |

| Reference photos | 1,000 | 2,000 | 3,000 | 4,000 |
|---|---|---|---|---|
| FID, SD v1.5 (n = 1,000) | 68.0 | 58.6 | 55.9 | 53.9 |

Guidance ranking at n = 300 against n = 500: Spearman ρ = 0.94. The lowest-FID scale is w = 3 at both sizes, and w = 1 and w = 10 are the two worst at both. The only change in order is between w = 2 and w = 7.5, whose FIDs at n = 300 differ by 0.11 (110.64 against 110.53), less than the 1.4 spread between random subsets of 300.

![FID (left) and KID (right) against the number of images for real COCO photos and SD v1.5. Dashed: fit FID∞ + a/n; dotted: the extrapolated FID∞. Error bars: std over 5 random subsets.](../../outputs/milestone3/figures/fid_vs_n.png)

Three things follow from Table 2:

1. **FID values are only comparable at equal n.** FID of real photos falls by a factor of four between n = 100 and 1,000 and is still falling. It also depends on the reference set: SD v1.5 at n = 1,000 drops from 68.0 to 53.9 as the reference grows from 1,000 to 4,000 photos. Our absolute FIDs are not comparable with published FID-10k or FID-30k values. The a/n fit is approximate (RMSE ≈ 4, and it undershoots at n = 1,000), so FID∞ is only a rough estimate.
2. **The gap between generated and real is stable from n = 300.** It has the same sign at every n and grows only slowly, from 8.3 at n = 300 to 11.0 at n = 1,000 and about 12 extrapolated. KID gives a constant gap of about 5.3 ×10⁻³ at every n, including n = 100. Below n = 300 the FID gap is less than twice the spread between subsets.
3. **Rankings are stable, small differences are not.** The ordering of the guidance scales does not depend on n where the FIDs differ by more than the subset spread. Differences smaller than about 1.5 FID at n = 300, or about 1 at n = 500, are not resolved. We use this threshold below: w = 3 and w = 5, the three models, and the CLIP-layer variants are within it.

By the criterion of Section 2.3, n = 300 to 1,000 is enough for the comparisons we draw conclusions from, as long as each FID is read next to the real-photo floor at the same n and checked against KID. It is not enough to rank settings whose FIDs differ by about 1.

### 3.2 Prompt-image alignment

![Real photo (top) and SD v1.5 image (bottom) for the first eight captions that name at least two COCO objects. Green: objects the detector finds; red: missed.](../../outputs/milestone3/figures/main_alignment_gallery.png)

![The multi-object captions with the lowest object recall among those whose real photo shows every object.](../../outputs/milestone3/figures/main_failures.png)

![Object recall per COCO category (categories named in at least 15 captions), real photos against SD v1.5.](../../outputs/milestone3/figures/main_category_recall.png)

![CLIP score of SD v1.5 images grouped by the fraction of the caption's objects found (captions naming two or more objects).](../../outputs/milestone3/figures/main_clip_vs_objects.png)

**Typical captions (Figure 3, no selection).** Seven of the eight images show the main subject and the setting correctly. The misses are secondary objects. The bathroom has a sink and a toilet but no toothbrush. In the cup-and-saucer clock caption, SD v1.5 draws a cup and saucer next to an ornate golden ornament, but no clock, because it reads "clock" as a separate object instead of a clock made of cups. The detector also misses a spoon in the banana split in both the real and the generated image, and finds a dining table in the generated image that the real photo does not show. The generated images are closer, more centred and more saturated than the photos. Their CLIP score is higher than the photo's in five of the eight.

**Failures (Figure 4).** The eight captions with the lowest recall show four kinds of error:

- **Secondary object left out.** A road with a bicycle lane but no bicycles or cars. A road with a bus but no car. A subway train with no bicycles. An office with no phones.
- **Object replaced by a related one.** "Many caps and gloves … in a baseball dugout" becomes rows of folded jerseys and caps, with no gloves or players.
- **Viewpoint reinterpreted.** "Man taking a picture of food" is drawn from the man's own point of view, so he appears only as hands holding a phone. "A person holding a piece of broccoli" shows only a hand.
- **Counting.** "Two children" become three.

The first image of Figure 4 is a detector miss rather than a generation error: three children sit clearly in the open boot of a car, but no person is found. It does not show a suitcase, however. Some of the lowest recalls therefore come from the detector, which is why we compare against the real-photo row and do not read a single image's score as ground truth.

**Hardest categories (Figure 5).** The largest drops from real photos to SD v1.5 are car (0.60 against 0.84), bicycle (0.67 against 1.00), toilet (0.78 against 0.94), clock (0.76 against 0.92) and chair (0.81 against 0.95). These are mostly objects that captions mention as part of the scene rather than as the subject. Person, the most frequent category (391 captions), is close (0.85 against 0.86). Sports ball is low for both (0.63), because the ball is small and the detector misses it in the real photos too. Train, sink, bowl and bear are found more often in the generated images than in the photos, because SD v1.5 draws the named object large and in the centre.

**CLIP score does not flag missing objects (Figure 6).** For captions with two or more objects, the median CLIP score is 25.5 when half of the objects are found (86 images) and 27.1 when all are found (277 images). The interquartile ranges overlap almost completely, and the spread within each group (about 5 points) is larger than the difference between groups. No CLIP threshold would separate images that drop an object from images that do not. This confirms the Milestone 2 observation and is the reason for adding object recall.

### 3.3 Guidance scale sensitivity (Experiment 2)

Table 3. Guidance sweep on 500 captions (`results/guidance_summary.json`). The last two columns are paired differences from w = 7.5 (mean ± 95% CI).

| w | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs 7.5 | ΔRecall vs 7.5 |
|---|---|---|---|---|---|---|---|
| real photos | 73.70 | −0.12 ± 1.09 | 17.85 ± 1.96 | 25.75 ± 0.34 | 0.933 ± 0.018 | | |
| 1 | 97.08 | 13.15 ± 4.99 | 12.38 ± 1.12 | 21.92 ± 0.34 | 0.806 ± 0.032 | −4.85 ± 0.39 | −0.085 ± 0.033 |
| 2 | 81.40 | 1.52 ± 1.26 | 17.31 ± 1.89 | 25.25 ± 0.27 | 0.865 ± 0.026 | −1.51 ± 0.27 | −0.027 ± 0.025 |
| 3 | **79.89** | 2.01 ± 1.66 | **17.45 ± 1.78** | 25.96 ± 0.26 | 0.886 ± 0.024 | −0.80 ± 0.23 | −0.006 ± 0.022 |
| 5 | 81.03 | 3.95 ± 2.25 | 17.18 ± 1.52 | 26.53 ± 0.28 | **0.903 ± 0.022** | −0.24 ± 0.18 | +0.011 ± 0.017 |
| 7.5 | 84.09 | 5.59 ± 2.55 | 16.88 ± 1.87 | 26.76 ± 0.28 | 0.892 ± 0.023 | 0 | 0 |
| 10 | 85.58 | 6.45 ± 2.45 | 16.75 ± 1.70 | **26.88 ± 0.28** | 0.900 ± 0.023 | +0.12 ± 0.15 | +0.009 ± 0.017 |

![FID, KID, Inception Score, CLIP score and object recall against the guidance scale (500 captions). Dashed: real photos.](../../outputs/milestone3/figures/guidance_metrics.png)

![FID against CLIP score as w changes.](../../outputs/milestone3/figures/guidance_tradeoff.png)

![The same caption and seed at each guidance scale.](../../outputs/milestone3/figures/guidance_grid.png)

**Realism is best at low guidance.** FID is lowest at w = 3 (79.9) and rises steadily to 85.6 at w = 10. KID is lowest at w = 2 to 3 (1.5 to 2.0 ×10⁻³, both within one standard deviation of each other) and rises to 6.4 at w = 10. Inception Score peaks at w = 2 to 3, close to that of the real photos. Without guidance (w = 1) every metric is worst: FID 97.1, KID 13.2, IS 12.4. Figure 9 shows why: at w = 1 the images are blurred, cluttered collages in which the subject is hard to make out (the skier is lost in snow and equipment, the banana split is a shapeless dessert).

**Alignment levels off at w = 5.** CLIP score rises with every increase in w, but the gains shrink: +3.3 from w = 1 to 2, +0.7 from 2 to 3, +0.6 from 3 to 5, +0.2 from 5 to 7.5, and +0.1 (not significant) from 7.5 to 10. Object recall rises up to w = 5 (0.903) and is flat after that. The differences from w = 7.5 at w = 3, 5 and 10 are within their confidence intervals. In Figure 9 the content of the image is fixed by w = 5. Higher scales sharpen and simplify it, give higher contrast and more saturated colour (mean saturation 0.24 at w = 1, 0.35 at w = 7.5 and 0.38 at w = 10, against 0.33 for the real photos), and in the skier row turn the image almost black and white.

**Trade-off.** Figure 8 is the realism-alignment trade-off of classifier-free guidance (Ho and Salimans, 2022). Raising w from 1 to 3 improves both FID and CLIP score. Above w = 3, FID gets worse while CLIP score still rises. On our metrics w = 3 to 5 is the best compromise. At w = 5, CLIP score and object recall are within 0.24 and 0.011 of w = 7.5, and FID is 3 points lower. The common default w = 7.5 gives up some realism for a small gain in CLIP score. FID does not separate w = 3 from w = 5 at this n (Section 3.1), so we do not claim one of them is best.

### 3.4 Embedding choice (Experiment 3)

![BERT-to-CLIP adapter training: loss and validation cosine similarity to CLIP's output.](../../outputs/milestone3/figures/adapter_training.png)

**Adapter training (Figure 10).** The adapter trains in 15 minutes on the T4. Validation loss falls from 0.65 after the first epoch to 0.375 and is flat from epoch 12. The cosine similarity of its output to CLIP's on held-out captions is 0.848 over all token positions and 0.823 at the end-of-text position, against 0.0007 for raw BERT and 0.510 between the CLIP embeddings of two unrelated captions. Training loss (0.261) ends below validation loss, so the adapter overfits a little to the training captions. Validation loss does not rise, so we keep the last epoch.

Table 4. Text embedding given to the SD v1.5 U-Net, 300 captions (`results/embedding_summary.json`). "Cos. to CLIP" is the mean cosine similarity of the token embeddings to the default CLIP embedding. Paired differences are mean ± 95% CI.

| Variant | Cos. to CLIP | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs default | ΔRecall vs default |
|---|---|---|---|---|---|---|---|---|
| real photos | | 103.03 | 0.03 ± 1.00 | 13.57 ± 1.27 | 25.84 ± 0.44 | 0.933 ± 0.024 | | |
| CLIP last layer (default) | 1.000 | 110.53 | 5.89 ± 2.19 | 12.80 ± 2.14 | 26.86 ± 0.38 | 0.899 ± 0.029 | 0 | 0 |
| CLIP penultimate layer | 0.824 | 110.49 | 5.81 ± 2.13 | 13.15 ± 1.96 | 26.13 ± 0.34 | 0.906 ± 0.028 | −0.73 ± 0.33 | +0.008 ± 0.023 |
| CLIP sentence vector only | 0.802 | 116.33 | 6.86 ± 1.19 | 10.74 ± 0.91 | 25.09 ± 0.38 | 0.865 ± 0.033 | −1.77 ± 0.39 | −0.034 ± 0.032 |
| BERT, no adapter | 0.003 | 182.52 | 35.91 ± 3.26 | 6.97 ± 0.83 | 9.09 ± 0.42 | 0.092 ± 0.030 | −17.77 ± 0.57 | −0.807 ± 0.042 |
| BERT + adapter | 0.841 | 109.59 | 4.99 ± 2.03 | 13.41 ± 1.35 | 23.56 ± 0.42 | 0.871 ± 0.032 | −3.30 ± 0.49 | −0.028 ± 0.034 |

![Metrics for each text embedding (300 captions).](../../outputs/milestone3/figures/embedding_metrics.png)

![The same caption and seed with each text embedding.](../../outputs/milestone3/figures/embedding_grid.png)

**The U-Net needs an embedding in CLIP's space.** With raw BERT embeddings (cosine 0.003 to CLIP), SD v1.5 ignores the caption. The images in Figure 12 are posters with garbled lettering, empty interiors and abstract patterns, unrelated to the prompt. CLIP score falls to 9.1, the level of a real photo paired with a random caption (8.7, `results/real_reference.json`). Object recall is 0.09, below the detector's false-positive level, and FID (182.5) and KID (35.9) are by far the worst of all configurations. Having the same width (768) is not enough, because the U-Net's cross-attention was trained on one specific embedding space.

**A small text-only adapter recovers most of the alignment.** The BERT adapter was trained on captions only, without images and without changing the U-Net. It brings BERT to the realism of the default CLIP embedding: FID 109.6 and KID 5.0 against 110.5 and 5.9, a difference within the subset spread. Object recall comes back to 0.871, not significantly below the default (−0.028 ± 0.034). CLIP score stays 3.3 points lower. In Figure 12 the adapter images keep the scene type, the layout and the main subject, but lose details of the caption. The banana split has no bananas, the bananas on the woman's table become apples and oranges, and the woman is not drawn as the caption describes her. A cosine of 0.84 is enough to place the image in the right scene, but the remaining error loses fine attributes, which is what CLIP score measures and object recall partly misses. Captions with two or more objects show this too (recall 0.804 against 0.851).

**CLIP variants.** The penultimate layer ("CLIP skip") changes the images (Figure 12) but not their quality. FID, KID and object recall are the same as the default, and CLIP score is 0.7 lower, which is expected because the U-Net was trained on the last layer. Replacing every token with the sentence vector costs more: FID +5.8, CLIP score −1.8, and object recall for two or more objects drops from 0.851 to 0.791. The U-Net uses the per-word embeddings to place the individual objects. A single sentence summary keeps the main subject but loses secondary objects (in Figure 12 the bananas disappear from the woman's table).

**Choice of encoder.** For SD v1.5 the CLIP last layer remains the best embedding, and the only one the U-Net was trained with. BERT can only be used through a learned mapping into CLIP's space, and even then it loses some alignment. The comparison with another model's built-in encoder (OpenCLIP ViT-H/14 in SD v2.1-base) is in Section 3.5.

### 3.5 Model comparison (Experiment 4)

Table 5. Three models with the same captions, seeds and sampler, 500 captions (`results/models_summary.json`). Paired differences are mean ± 95% CI.

| Model | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP score ↑ | Object recall ↑ | ΔCLIP vs v1.5 | ΔRecall vs v1.5 | s / image |
|---|---|---|---|---|---|---|---|---|
| real photos | 73.70 | −0.12 ± 1.09 | 17.85 ± 1.96 | 25.75 ± 0.34 | 0.933 ± 0.018 | | | |
| SD v1.4 | 83.67 | 5.88 ± 2.73 | 17.45 ± 1.80 | 26.68 ± 0.27 | 0.882 ± 0.024 | −0.08 ± 0.21 | −0.009 ± 0.020 | 3.10 |
| SD v1.5 | 84.09 | 5.59 ± 2.55 | 16.88 ± 1.87 | 26.76 ± 0.28 | 0.892 ± 0.023 | 0 | 0 | 3.12 |
| SD v2.1-base | 84.99 | 6.20 ± 2.17 | 17.00 ± 0.72 | 26.35 ± 0.29 | **0.940 ± 0.018** | −0.41 ± 0.25 | **+0.048 ± 0.023** | 2.84 |

![Metrics for each model (500 captions).](../../outputs/milestone3/figures/models_metrics.png)

![Object recall per category for each model.](../../outputs/milestone3/figures/models_category_recall.png)

![The same caption and seed with each model, next to the real photo.](../../outputs/milestone3/figures/models_grid.png)

![All guidance scales and models in the FID–CLIP plane.](../../outputs/milestone3/figures/overview_tradeoff.png)

**Realism is the same for all three models.** Their FIDs lie within 1.3 of each other (83.7 to 85.0), which is close to the spread between random subsets at n = 500, and their KIDs overlap within one standard deviation. At this sample size, and at 512 px with 20 DPM-Solver++ steps, we cannot rank the models by realism.

**SD v1.4 and v1.5 are interchangeable.** They share architecture and text encoder, and differ only in the length of fine-tuning. CLIP score and object recall are the same within their confidence intervals. In Figure 15 they often produce the same composition from the same seed (banana split, woman with bananas, two men with a controller).

**SD v2.1-base draws the objects in the caption more often.** Its object recall is 0.940, 0.048 ± 0.023 above SD v1.5 and equal to the real photos (0.933). For two or more objects it is 0.907 against 0.847. Figure 14 shows that the gain is broad: person 0.93 against 0.86, clock 1.00 against 0.69, dog 0.88 against 0.82, dining table 0.96 against 0.93. In Figure 15 it is the only model that draws a clock for "ornate cup and saucer clock". Car remains the hardest category for all models (0.46 to 0.62 against 0.85 for the photos). SD v2.1-base is also about 9% faster per image.

**CLIP score and object recall disagree.** SD v2.1-base has a slightly *lower* CLIP score (−0.41 ± 0.25) despite the higher object recall. One likely reason is that SD v1.x is conditioned on the same CLIP ViT-L/14 text encoder that computes CLIP score, so its images may be favoured by that metric. SD v2.1-base uses OpenCLIP ViT-H/14. This is a further reason not to rely on CLIP score alone when the models compared use different text encoders.

**Text encoder.** SD v2.1-base answers the brief's comparison with another model's built-in encoder. A different text encoder trained *together* with its U-Net (OpenCLIP ViT-H/14) gives at least the same realism and better object-level alignment. BERT bolted onto SD v1.5 through an adapter (Section 3.4) gives the same realism but lower alignment. The encoder matters less in itself than whether the U-Net was trained on it.

Figure 16 places all configurations in the FID-CLIP plane. The choice of guidance scale moves a model further than the choice between the three models: across w = 1 to 10, CLIP score spans 5 points and FID 17, while the three models are within 0.4 in CLIP score and 1.3 in FID.

### 3.6 Summary table

Table 6. Every image set scored on the same first 300 captions (`results/metrics_common_n.md`), so that all rows can be compared directly. `results/metrics_table.md` gives every configuration at the sample size of its own experiment.

| Configuration | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP ↑ | Obj. recall ↑ | Recall, ≥ 2 obj. ↑ | s / image |
|---|---|---|---|---|---|---|---|
| real COCO photos | 103.03 | 0.03 ± 1.00 | 13.57 ± 1.27 | 25.84 ± 0.44 | 0.933 ± 0.024 | 0.896 ± 0.037 | – |
| SD v1.5, w = 1 | 129.41 | 15.42 ± 5.70 | 10.01 ± 0.93 | 21.91 ± 0.44 | 0.807 ± 0.042 | 0.767 ± 0.057 | 1.78 |
| SD v1.5, w = 2 | 110.64 | 1.54 ± 1.31 | 12.72 ± 1.32 | 25.28 ± 0.36 | 0.880 ± 0.033 | 0.843 ± 0.046 | 3.13 |
| SD v1.5, w = 3 | 107.55 | 2.14 ± 1.27 | 13.02 ± 1.59 | 25.98 ± 0.34 | 0.898 ± 0.030 | 0.859 ± 0.044 | 3.12 |
| SD v1.5, w = 5 | 107.90 | 4.19 ± 2.08 | 12.91 ± 2.08 | 26.60 ± 0.36 | 0.917 ± 0.027 | 0.876 ± 0.041 | 3.13 |
| SD v1.5, w = 7.5 (default) | 110.53 | 5.89 ± 2.19 | 12.80 ± 2.14 | 26.86 ± 0.38 | 0.899 ± 0.029 | 0.851 ± 0.041 | 3.12 |
| SD v1.5, w = 10 | 112.02 | 6.93 ± 2.30 | 12.81 ± 1.71 | 26.93 ± 0.36 | 0.906 ± 0.029 | 0.867 ± 0.041 | 2.95 |
| SD v1.5, CLIP penultimate layer | 110.49 | 5.81 ± 2.13 | 13.15 ± 1.96 | 26.13 ± 0.34 | 0.906 ± 0.028 | 0.851 ± 0.042 | 3.34 |
| SD v1.5, CLIP sentence vector only | 116.33 | 6.86 ± 1.19 | 10.74 ± 0.91 | 25.09 ± 0.38 | 0.865 ± 0.033 | 0.791 ± 0.047 | 3.35 |
| SD v1.5, BERT, no adapter | 182.52 | 35.91 ± 3.26 | 6.97 ± 0.83 | 9.09 ± 0.42 | 0.092 ± 0.030 | 0.092 ± 0.034 | 3.16 |
| SD v1.5, BERT + adapter | 109.59 | 4.99 ± 2.03 | 13.41 ± 1.35 | 23.56 ± 0.42 | 0.871 ± 0.032 | 0.804 ± 0.045 | 3.10 |
| SD v1.4, w = 7.5 | 111.45 | 6.49 ± 2.55 | 12.97 ± 1.42 | 26.75 ± 0.34 | 0.892 ± 0.030 | 0.836 ± 0.045 | 3.10 |
| SD v2.1-base, w = 7.5 | 113.91 | 6.61 ± 1.85 | 13.32 ± 1.03 | 26.44 ± 0.37 | 0.952 ± 0.021 | 0.924 ± 0.034 | 2.84 |

### 3.7 Summary of findings

1. **Sample size.** With 4,000 reference photos and 300 to 1,000 generated images, FID ranks settings consistently when they differ by more than about 1.5 (n = 300) or 1 (n = 500). Absolute FID is mostly sample-size bias and is only interpreted next to the real-photo floor at the same n. KID confirms every FID conclusion.
2. **SD v1.5 at the default settings** is measurably less realistic than COCO photos (KID 5.7 ×10⁻³, FID gap 11 at n = 1,000). It scores *higher* than the photos on CLIP score but misses an object in the caption 4 points more often, mostly secondary objects such as cars, bicycles and clocks.
3. **CLIP score alone is not enough.** It does not separate images that drop an object from images that do not, and it ranks SD v2.1-base below SD v1.5 although SD v2.1-base finds more objects.
4. **Guidance.** Realism is best at w = 2 to 3, alignment levels off at w = 5, and w = 7.5 to 10 mainly adds contrast and saturation. w = 3 to 5 is the best compromise on our metrics.
5. **Embedding.** The U-Net only works with embeddings in the space it was trained on. Raw BERT fails completely. A 39M-parameter adapter trained on text alone recovers the realism and most of the object recall, but not the fine details of the caption.
6. **Models.** The three models are equally realistic at this n. SD v2.1-base, whose OpenCLIP encoder was trained with its U-Net, has the best object recall (0.940, equal to real photos) and is the fastest.

## References

- Chong and Forsyth (2020). Effectively unbiased FID and Inception Score and where to find them. CVPR.
- Heusel et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. NeurIPS.
- Bińkowski et al. (2018). Demystifying MMD GANs. ICLR.
- Salimans et al. (2016). Improved techniques for training GANs. NeurIPS.
- Hessel et al. (2021). CLIPScore: a reference-free evaluation metric for image captioning. EMNLP.
- Minderer, Gritsenko and Houlsby (2023). Scaling open-vocabulary object detection. NeurIPS.
- Ho and Salimans (2022). Classifier-free diffusion guidance. arXiv:2207.12598.
- Rombach et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR.
- Lu et al. (2022). DPM-Solver++: fast solver for guided sampling of diffusion probabilistic models. arXiv:2211.01095.
