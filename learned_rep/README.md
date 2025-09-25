# How To: Run CLIP Text-Decomposition Experiments with SPI Data

This guide stitches together SPI’s data pipeline with the CLIP Text-Span tooling and the three scripts you attached, so you can (1) generate data, (2) prepare CLIP decomposition code, (3) compute per-class heatmaps (“scores”) for **FLUX** and **ImageNet**, and (4) run the full statistical experiment.

---

## Prerequisites

* Python 3.10+ with Conda (recommended).
* A CUDA-enabled GPU (recommended).
* A Hugging Face access token with permission to read ImageNet-1k on HF Datasets:

  ```bash
  export HUGGING_FACE_TOKEN=hf_xxx   # put your token here
  ```
* Git and basic CLI tools.

---

## 1) Data generation (SPI)

Follow SPI’s instructions to set up the environment, generate synthetic images (e.g., FLUX.1), and compute model predictions.

### 1.1 Create the SPI Conda env

From the SPI repo root:

```bash
git clone https://github.com/Meshiba/spi.git
cd spi
conda env create -f spi/requirements.yml
conda activate spi
```

SPI documents this under *Usage Instructions → Setting Up a Conda Environment*. ([GitHub][1])

### 1.2 Generate synthetic images (e.g., FLUX)

SPI provides scripts under `spi/scripts/generate_images/` to synthesize images with Stable Diffusion v1.5 or FLUX v1. Example command structure:

```bash
python spi/scripts/generate_images/generate_<MODEL>_images.py \
  --out_dir ./generated/flux \
  --classes_file ./spi/data/imagenet_class_list.txt \
  --num_images_per_class 100
```

SPI’s README points to these scripts as the entry point for “Generating Synthetic Images.” ([GitHub][1])

> Tip: Organize outputs by ImageNet class ID so your folder structure looks like:
>
> ```
> ./generated/flux/000/*.png
> ./generated/flux/001/*.png
> ...
> ```

### 1.3 Generate CLIP predictions (“scores”)

SPI includes scripts to compute CLIP scores on **synthetic** and **real** images:

```bash
# synthetic
python spi/scripts/generate_scores/generate_scores_clip_synth.py \
  --images_root ./generated/flux \
  --save_path   ./spi/data/imagenet_synth_scores.parquet

# real (if using a local real ImageNet copy)
python spi/scripts/generate_scores/generate_scores_clip_real.py \
  --images_root /path/to/imagenet/val \
  --save_path   ./spi/data/imagenet_real_scores.parquet
```

See “Generating Model Predictions” in SPI’s README (CLIP score generation scripts for *real/synth*). ([GitHub][1])

> Note: SPI also ships precomputed predictions under `data/` (see README), but if you’re reproducing your own runs, generate fresh ones. ([GitHub][1])

---

## 2) Clone & prepare “Interpreting CLIP’s Image Representation via Text-Based Decomposition”

Clone the repo and create the Conda env specified by the project:

```bash
git clone https://github.com/yossigandelsman/clip_text_span.git
cd clip_text_span
conda env create -f environment.yml
conda activate prsclip
```

The README shows the `environment.yml`-based setup and the main preprocessing commands. ([GitHub][2])

If you plan to **import** modules (e.g., `utils.factory`, `prs_hook`) from this repo (as the attached scripts do), either work from this repo’s root, or add it to your `PYTHONPATH`:

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
```

Optional (as needed by your workflow), the repo documents commands to:

* Compute PRS tensors for ImageNet with CLIP (ViT-\* models): `compute_prs.py` …
* Compute text projections for ImageNet labels: `compute_text_projection.py` …
  See the “Setup” and “Preprocessing” sections for typical invocations. ([GitHub][2])

---

## 3) Generate class-relevance heatmaps (“scores”) for **FLUX** and **ImageNet**

You attached two scripts that produce per-patch, per-class heatmaps with the CLIP model, writing `heatmaps.npy` per class.

> ⚙️ Environment: make sure you’re in the `prsclip` env (from step 2) and have `HUGGING_FACE_TOKEN` set.

### 3.1 FLUX (synthetic) heatmaps

Run from the directory that contains the script and the `clip_text_span` repo on `PYTHONPATH`:

```bash
python generate_flux_heatmaps.py
```

* **Inputs**: looks for synthesized images under `./generated/flux/<class_id>/*.png`.
* **Model**: default `ViT-L-14`, pretrained `laion2b_s32b_b82k`.
* **Outputs**: saves to `./CLIP-DC/flux/L22.H6/<class_id>/heatmaps.npy`.&#x20;

> If your generated images are elsewhere, update `base_input_data_dir` in the script (search for `./generated/flux`).

### 3.2 ImageNet (real) heatmaps

```bash
python generate_imagnet_heatmaps.py
```

* **Inputs**: loads the ImageNet-1k validation split from Hugging Face Datasets (`ILSVRC/imagenet-1k`); requires your HF token.
* **Model**: default `ViT-L-14`, pretrained `laion2b_s32b_b82k`.
* **Outputs**: saves to `./CLIP-DC/imagenet/L22.H6/<class_id>/heatmaps.npy`.&#x20;

> Note: The script name is `generate_imagnet_heatmaps.py` (with **“magnet”**). Keep it as is, or rename consistently if you prefer.

---

## 4) Run the full experiment with the provided script

Run the experiment/analysis script you attached:

```bash
python run_exp.py
```

What it does (at a glance):

* Loads **real** heatmaps from `./CLIP-DC/imagenet/L22.H6/...` and **synthetic** heatmaps from `./CLIP-DC/flux/L22.H6/...`.
* Reduces heatmaps to a per-example scalar (mean over spatial dims), builds **positive** vs **negative** groups via **class ID lists**, and runs multiple Monte-Carlo one-sided tests comparing methods (**OnlyReal**, **OnlySynth**, **GESPI**).
* Writes results and plots under `./results/v<N>/` (auto-incremented).&#x20;

### 4.1 Minimal edits you may need

Open `run_exp.py` and check the following before running:

* **Class sets**: define `pos_class_id` and `neg_class_id` lists (they are referenced later on). Pick class IDs that align with those you computed heatmaps for.&#x20;
* **Layer/Head**: if you changed `target_layer` / `target_head` in the heatmap scripts, make sure the `base_dir` paths in `run_exp.py` match (e.g., `L22.H6`).&#x20;
* **Concurrency**: `n_jobs` controls parallelism in the outer loop; defaults to all CPUs if `None`. Adjust if needed.&#x20;

### 4.2 Expected outputs

Under `./results/v<N>/` you’ll find:

* `exp_params1.json`, `exp_params2.json` – the parameters used.
* `results_power.parquet` – estimated power across seeds/configs.
* `results_type_I_error.parquet` – Type-I error evaluation.
* PDF plots (box/line) under the same folder.&#x20;

---

## Recommended directory layout

```
project-root/
├─ spi/                                   # cloned in step 1
├─ clip_text_span/                        # cloned in step 2
├─ generated/
│  └─ flux/
│     ├─ 000/*.png
│     ├─ 001/*.png
│     └─ ...
├─ CLIP-DC/
│  ├─ flux/     └─ L22.H6/<class_id>/heatmaps.npy   # from step 3.1
│  └─ imagenet/ └─ L22.H6/<class_id>/heatmaps.npy   # from step 3.2
├─ generate_flux_heatmaps.py
├─ generate_imagnet_heatmaps.py
└─ run_exp.py.py
```

---

## Troubleshooting / Tips

* **HF token / ImageNet access**: `generate_imagnet_heatmaps.py` calls `huggingface_hub.login()`; ensure `HUGGING_FACE_TOKEN` is set in the shell that runs the script.&#x20;
* **GPU selection**: Each script auto-selects `cuda:0` if available; otherwise falls back to CPU. You can force a device by setting `CUDA_VISIBLE_DEVICES` or editing the `device` variable in the scripts. &#x20;
* **PYTHONPATH**: The heatmap scripts import from `clip_text_span` (`prs_hook`, `utils.factory`, etc.). Run them from a shell where `clip_text_span` is on `PYTHONPATH` (see step 2).
* **Class IDs**: Both heatmap scripts iterate over specific ImageNet class ID lists; adjust them to your needs (and ensure matching availability of generated images for FLUX). &#x20;
* **Output shape**: Each `heatmaps.npy` is a stack of `[1, H', W']` response maps per example (upsampled to patch size); downstream code averages over spatial dims. &#x20;

---

## References

* **SPI (Synthetic-Powered Predictive Inference)** — setup & data generation, CLIP score scripts, experiment runner and examples. ([GitHub][1])
* **Interpreting CLIP’s Image Representation via Text-Based Decomposition** — environment and preprocessing commands (`environment.yml`, `compute_prs.py`, `compute_text_projection.py`). ([GitHub][2])

---

[1]: https://github.com/Meshiba/spi.git "GitHub - Meshiba/spi"
[2]: https://github.com/yossigandelsman/clip_text_span.git "GitHub - yossigandelsman/clip_text_span: official implementation of \"Interpreting CLIP's Image Representation via Text-Based Decomposition\""
