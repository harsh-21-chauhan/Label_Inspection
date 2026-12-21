<div align="center">

# Industrial Bottle Label Text Localization & Print Defect Detection

**Research Internship · Pennsylvania State University, USA**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-412991)

</div>

Inspecting printed text on curved, glossy bottle labels is a cold-start problem: no public dataset of real print defects exists.
This repo builds that data (CLIP-curated curved-text images plus an OpenCV defect engine) and a two-stage lightweight pipeline: **DBNet** localizes curved text, **ShuffleNet V2** classifies each text patch as PASS or DEFECT.

<br>

## Key Results

| Task | Model | Evaluation set | Key metric | Speed |
|:--|:--|:--|:--|:--|
| Defect classification | ShuffleNet V2 1.0x<br>1.26 M params, 4.95 MB | 240 held-out patches<br>(60 normal + 180 synthetic defective) | **Precision 92.9%**<br>**Recall 86.7%**<br>**F1 0.897** | **6.4 to 6.8 ms / patch**<br>(~150 FPS) |
| Curved-text localization | DBNet (ResNet-18 + FPN)<br>12.3 M params | 63 curated test images | Pixel IoU<br>peak 0.53, mean 0.08 | ~35 ms / image |
| Domain curation | CLIP ViT-B/32, zero-shot | 3,055 CTW1500 + Total-Text images | 415 packaging images kept (13.6%) | offline |

> [!NOTE]
> All numbers were re-measured from the saved checkpoints with the repo's own evaluation code. Speeds are **model forward pass only** (batch 1, no pre/post-processing) on Apple Silicon (PyTorch MPS): 224x224 for ShuffleNet V2, 640x640 for DBNet.

<br>

## Contents

1. [System Architecture](#1-system-architecture)
2. [Design Iterations](#2-design-iterations)
3. [Dataset Curation & Defect Synthesis](#3-dataset-curation--defect-synthesis)
4. [Stage 1: DBNet Loss & Metric](#4-stage-1-dbnet-loss--metric)
5. [Stage 2: ShuffleNet V2 Loss & Metrics](#5-stage-2-shufflenet-v2-loss--metrics)
6. [Visual Results](#6-visual-results)
7. [Quickstart](#7-quickstart)
8. [Limitations & v2 Roadmap](#8-limitations--v2-roadmap)

<br>

## 1. System Architecture

```
 ┌──────────────────────────────┐   ┌──────────────────────────────┐
 │ CTW1500 + Total-Text         │   │ Web-scraped product photos   │
 │ curved scene text            │   │ Bing crawl + EasyOCR labels  │
 └──────────────┬───────────────┘   └──────────────┬───────────────┘
                ▼                                  │
 ┌──────────────────────────────┐                  │
 │ CLIP zero-shot filter        │                  │
 │ keep if score > 0.020        │                  │
 └──────────────┬───────────────┘                  │
                └────────────────┬─────────────────┘
                                 ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │          Curated COCO-polygon set: 270 train / 63 test          │
 └──────────────┬──────────────────────────────────┬───────────────┘
                ▼                                  ▼
 ┌──────────────────────────────┐   ┌──────────────────────────────┐
 │ STAGE 1 · DBNet (640x640)    │   │ 300 GT text crops (224x224)  │
 │ ResNet-18 → FPN → DB head    │   │                              │
 │ outputs P, T, B              │   │ OpenCV defect engine         │
 │                              │   │ normal · missing · blur ·    │
 │ text-region contours         │   │ adhesion → 1,200 patches     │
 └──────────────┬───────────────┘   └──────────────┬───────────────┘
                │                                  ▼
                │                   ┌──────────────────────────────┐
                └ ─ ─ ─ ─ ─ ─ ─ ─ ─▶│ STAGE 2 · ShuffleNet V2 1.0x │
                   (planned v2)     │ PASS / DEFECT + confidence   │
                                    └──────────────────────────────┘
```

> [!IMPORTANT]
> The two stages are currently trained and evaluated **independently**. ShuffleNet V2 receives ground-truth crops; feeding it DBNet's crops end-to-end is the v2 milestone.

<br>

## 2. Design Iterations

| # | Approach | Why it was dropped or kept |
|:-:|:--|:--|
| 1 | **Classical CV + Tesseract**<br>CLAHE, Otsu / adaptive threshold, morphological closing, contours, Tesseract `--psm 7` | Fixed thresholds and axis-aligned boxes break on curved multi-line text and glare. OCR reads text but cannot judge print quality. |
| 2 | **SIFT alignment**<br>FLANN 2-NN, Lowe ratio 0.7, RANSAC homography | Needs textured, near-identical labels and is slow. Kept only as a data-creation tool. |
| 3 | **Mask R-CNN** (R50-FPN, 2 classes) | 43.9 M params with RPN + RoI heads. Instance segmentation is more than needed and too heavy for edge throughput. |
| 4 | **DBNet** (ResNet-18 + FPN) → final Stage 1 | Kept: 12.3 M params, single forward pass, segmentation output handles curved text. |
| 5 | **ShuffleNet V2 1.0x** → final Stage 2 | Kept: ~6.5 ms per patch. Needs tight text crops, which is why Stage 1 exists. |

<details>
<summary><b>Files per iteration</b></summary>

<br>

| # | Files |
|:-:|:--|
| 1 | `preprocessing.py`, `part2_localization.py`, `ocr.py`, `part2_ocr.py` |
| 2 | `part2_sift_alignment.py` |
| 3 | `part4_text_detection_model.py`, `part4_text_detection_dataset.py`, `part4_text_detection_train.py` |
| 4 | `part5_dbnet_model.py`, `part5_dbnet_dataset.py`, `part5_dbnet_train.py`, `part5_dbnet_test.py` |
| 5 | `model.py`, `dataset.py`, `train.py`, `test_shufflenet.py` |

</details>

<br>

## 3. Dataset Curation & Defect Synthesis

### 3.1 CLIP domain filter

Public curved-text datasets are mostly storefronts and street signs. `clip_filter_dataset.py` embeds every image with CLIP ViT-B/32 and scores it against 6 packaging prompts $`\mathcal{P}^{+}`$ and 6 scene prompts $`\mathcal{P}^{-}`$:

```math
\text{score}(x) \;=\; \frac{1}{|\mathcal{P}^{+}|}\sum_{p \in \mathcal{P}^{+}} \cos\big(f(x),\, g(p)\big) \;-\; \frac{1}{|\mathcal{P}^{-}|}\sum_{p \in \mathcal{P}^{-}} \cos\big(f(x),\, g(p)\big), \qquad \text{keep if } \text{score}(x) > 0.020
```

| Source | Kept | Rate |
|:--|--:|--:|
| CTW1500 | 167 / 1,500 | 11.1% |
| Total-Text | 248 / 1,555 | 15.9% |

### 3.2 Merged dataset

`colab_label_scraper_and_annotator.py` adds 77 web-scraped label photos (auto-annotated with EasyOCR). `merge_datasets.py` combines all sources into one COCO-polygon set.

| Split | Images | Text polygons | CTW1500 / Total-Text / Scraped |
|:--|--:|--:|:--:|
| `train_bottles_curated.json` | 270 | 3,475 | 95 / 113 / 62 |
| `test_bottles_curated.json` | 63 | 1,259 | 15 / 33 / 15 |

### 3.3 Synthetic defect engine (Stage 2 data)

`generate_defect_dataset.py` crops 300 ground-truth text regions (seed 42), resizes them to 224x224, and creates 1 normal + 3 defective versions of each. On dark ink over a light label, `dilate` eats strokes and `erode` thickens them.

| Defect mode | Physical cause | OpenCV operation |
|:--|:--|:--|
| Missing Code | clogged nozzle, faint print | `dilate`, 5x5 rect, 1 iter |
| Blurred Code | ink spread, defocus | `dilate` 3x3 rect + `GaussianBlur` 5x5, σ = 1.2 |
| Code Adhesion | excess ink, bridged characters | `erode`, 4x4 rect, 1 iter |

**Result: 1,200 patches** = 960 train (240 normal / 720 defective) + 240 val (60 / 180). All four versions of a crop stay in the same split.

<details>
<summary><b>Earlier synthesis variants and DBNet augmentation</b></summary>

<br>

- `part2_defect_synthesis.py`: whole-image 7x7 dilation x2, 3x3 dilation, 4x4 opening.
- `part3_data_augmentation.py`: defects blended only inside text polygons, `np.where(mask > 0, defective, original)`, applied to full CTW1500 (`outputs/ctw1500_augmented/`).
- `part5_dbnet_dataset.py` (on-the-fly, 3 variants per image):
  1. clean
  2. lighting jitter (α ∈ [0.80, 1.25], β ∈ [−18, 18]) + Gaussian blur (k ∈ {3, 5}, σ ∈ [0.6, 1.4])
  3. random 3x3 dilate / erode / median blur + contrast jitter ∈ [0.85, 1.15]

</details>

<br>

## 4. Stage 1: DBNet Loss & Metric

### 4.1 Differentiable binarization

The DB head predicts a probability map $`P`$ and a per-pixel threshold map $`T`$, combined into an approximate binary map $`\hat{B}`$:

```math
\hat{B}_{i,j} \;=\; \frac{1}{1 + e^{-k\,(P_{i,j} \,-\, T_{i,j})}}, \qquad k = 50
```

A hard step $`\mathbb{1}[P > t]`$ has zero gradient, so the threshold cannot be learned. The steep sigmoid is differentiable, letting the network learn **where** to cut. On curved, glossy labels this matters: glare and shadows shift local contrast, and a locally learned $`T`$ adapts where one global threshold fails.

### 4.2 Training loss

```math
\mathcal{L} \;=\; \underbrace{\mathcal{L}_{\text{BCE}}(P,\,G)}_{\text{probability}} \;+\; \alpha\,\underbrace{\mathcal{L}_{\text{BCE}}(\hat{B},\,G)}_{\text{binary}} \;+\; \beta\,\underbrace{\big\lVert\, M \odot (T - G^{*}) \,\big\rVert_{1}}_{\text{threshold}}, \qquad \alpha = 1.0,\;\; \beta = 10.0
```

| Symbol | Meaning |
|:--|:--|
| $`G`$ | ground-truth text mask (filled polygons) |
| $`G^{*}`$ | threshold target: 0.7 in the border band, 0.3 in the Vatti-shrunk core (ratio 0.4) |
| $`M`$ | mask restricting the L1 term to text polygons |

The 10x weight on the threshold term forces accurate **text boundaries**, which is exactly where adjacent curved lines merge or split.
Training: Adam, lr 1e-3, weight decay 1e-4, batch 4, 640x640, ImageNet-initialized ResNet-18.

### 4.3 Evaluation: pixel-level IoU

```math
\text{IoU} \;=\; \frac{|\,\hat{Y} \cap Y\,|}{|\,\hat{Y} \cup Y\,|}
```

$`\hat{Y}`$ is the predicted text mask (5x5 Gaussian smoothing → threshold $`\max(0.40,\ \mu + 0.8\sigma)`$ → 7x3 closing) and $`Y`$ the filled ground-truth polygons.

| Alternative | Why it was not used |
|:--|:--|
| Pixel accuracy | ~77% of test pixels are background, so predicting "no text" everywhere already scores ~77%. |
| Axis-aligned box IoU | Boxes around curved text are mostly background and reward sloppy masks. |

<br>

## 5. Stage 2: ShuffleNet V2 Loss & Metrics

### 5.1 Weighted cross-entropy

The training set is 1:3 normal to defective. Plain cross-entropy then leans toward "defect" and inflates false rejections. Each class gets an inverse-frequency weight:

```math
w_c = \frac{N}{C \cdot n_c} \quad\Rightarrow\quad w_{\text{normal}} = \frac{960}{2 \cdot 240} = 2.0, \qquad w_{\text{defect}} = \frac{960}{2 \cdot 720} \approx 0.67
```

```math
\mathcal{L}_{\text{WCE}} = -\frac{1}{\sum_i w_{y_i}} \sum_{i} w_{y_i} \log p_{i,\,y_i}
```

Training: SGD, lr 0.01, momentum 0.9, weight decay 5e-5, cosine annealing, batch 16, 224x224, flip (p = 0.3) + color jitter (0.15).

### 5.2 Metrics (240 validation patches)

| Metric | Value | Why it matters on a production line |
|:--|:--:|:--|
| Precision | **92.9%** | Share of rejections that were truly defective; the rest is wasted good product. |
| Recall | **86.7%** | Share of defects caught; misses ship to customers. |
| Specificity | 80.0% | Pass rate for good labels; drives yield. |
| Accuracy | 85.0% | Misleading at 1:3: "always defect" already scores 75%. |
| F1 | **0.897** | Balances precision and recall without rewarding the majority class. |
| F2 | 0.878 | Weights recall over precision: shipping a bad label costs more than re-checking a false alarm. |

```math
F_\beta = (1+\beta^2)\,\frac{\text{Precision}\cdot\text{Recall}}{\beta^2\,\text{Precision} + \text{Recall}}, \qquad \beta = 2 \text{ for } F_2
```

<table>
<tr>
<td valign="top" width="50%">

**Per-defect recall**

| Defect | Caught |
|:--|:--:|
| Blurred Code | 60 / 60 (100%) |
| Missing Code | 54 / 60 (90%) |
| Code Adhesion | 42 / 60 (**70%**) |

Adhesion (thickened strokes) looks most like bold normal print.

</td>
<td valign="top" width="50%">

**Confusion matrix**

| | Pred. normal | Pred. defect |
|:--|:--:|:--:|
| **True normal** | 48 | 12 |
| **True defect** | 24 | 156 |

Latency: 6.4 to 6.8 ms per 224x224 patch (MPS, model only).

</td>
</tr>
</table>

<br>

## 6. Visual Results

### Stage 2: ShuffleNet V2 on held-out patches

<p align="center">
  <img src="outputs/shufflenet_test_results/inspection_montage.jpg" width="640" alt="ShuffleNet V2 inspection montage">
</p>
<p align="center"><sub>Banner = prediction and confidence · bottom line = ground truth (correct / mismatch)</sub></p>

### Stage 1: DBNet detections and probability heatmaps

| Detected regions | Probability heatmap |
|:--:|:--:|
| <img src="outputs/dbnet_test_results/detected_scraped_bottle_label_0005.jpg" width="380"> | <img src="outputs/dbnet_test_results/heatmap_scraped_bottle_label_0005.jpg" width="380"> |
| <sub>IoU 0.53</sub> | |
| <img src="outputs/dbnet_test_results/detected_scraped_bottle_label_0002.jpg" width="380"> | <img src="outputs/dbnet_test_results/heatmap_scraped_bottle_label_0002.jpg" width="380"> |
| <sub>IoU 0.34</sub> | |

> [!WARNING]
> These are the two best-scoring test images, and both are web-scraped infographics rather than bottles. The model also fires on some non-text icons. On real product labels from CTW1500 the probability map is mostly flat ([example: no detection on a beer label](outputs/dbnet_test_results/detected_ctw_1077.jpg)). This is the main gap the v2 roadmap targets.

<br>

## 7. Quickstart

### Repository layout

```
├── clip_filter_dataset.py                   CLIP zero-shot domain filter
├── colab_label_scraper_and_annotator.*      Bing scraper + EasyOCR labels (Colab)
├── merge_datasets.py                        Merge sources into one COCO set
├── generate_defect_dataset.py               300 crops → 1,200 defect patches
│
├── model.py · dataset.py · train.py         Stage 2: ShuffleNet V2
├── test_shufflenet.py                       Stage 2 metrics, latency, montage
│
├── part5_dbnet_model.py                     Stage 1: ResNet-18 + FPN + DB head
├── part5_dbnet_dataset.py                   Polygon → probability / threshold maps
├── part5_dbnet_train.py · _test.py          Stage 1 training / IoU evaluation
│
├── part2_*.py · ocr.py · preprocessing.py   Classical baselines
├── part3_data_augmentation.py               Polygon-masked defect blending
├── part4_text_detection_*.py                Mask R-CNN baseline
│
├── data/                                    Curated datasets + defect_dataset/
└── outputs/                                 Result images (*.pth is git-ignored)
```

### Setup

Verified with Python 3.11, PyTorch 2.10, torchvision 0.25.

```bash
conda create -n label-inspect python=3.11 -y
conda activate label-inspect
pip install torch torchvision opencv-python numpy pillow shapely pyclipper

# optional: data curation and classical baselines only
pip install git+https://github.com/openai/CLIP.git pytesseract
```

### Run

Checkpoints are not committed, so train before evaluating. Run everything from the repo root.

**Stage 2: ShuffleNet V2**
```bash
python generate_defect_dataset.py                       # rebuild data/defect_dataset (seed 42)
python train.py --epochs 10 --batch_size 16 --lr 0.01   # → outputs/shufflenet_trained.pth
python test_shufflenet.py                               # → outputs/shufflenet_test_results/
```

**Stage 1: DBNet**
```bash
python part5_dbnet_train.py --epochs 5 --batch_size 4 --lr 0.001 --save_path outputs/dbnet_trained.pth
python part5_dbnet_test.py                              # → outputs/dbnet_test_results/
```

**Data curation** (needs raw Total-Text in `data/Total-Text/`)
```bash
python clip_filter_dataset.py --threshold 0.020 --data_dir data/Total-Text --output_dir data/Total-Text_filtered
python merge_datasets.py
```

> [!NOTE]
> `test_shufflenet.py` and `part5_dbnet_test.py` take no CLI flags and overwrite their output folders. Training reads `*_bottles_curated.json`, a curated subset of `*_merged.json`; the script that produced that subset is not in the repo yet.

<br>

## 8. Limitations & v2 Roadmap

### Current limitations

- **Synthetic defects only.** Stage 2 is trained and validated on 1,200 morphologically perturbed patches, not real factory defects. The blur defect includes a Gaussian blur, an easy shortcut (100% recall), so real-world recall will be lower.
- **No separate Stage 2 test set.** The checkpoint is chosen by best validation accuracy on the same 240 patches that are reported, and 29 source images contribute different crops to both train and val.
- **Stages not chained.** There is no end-to-end inference script yet.
- **Stage 1 is early-stage.** Pixel IoU peaks at 0.53 but averages 0.08 over 63 test images (0.13 on the 15 that `part5_dbnet_test.py` scores). The implementation simplifies the paper: constant 0.7 / 0.3 threshold targets, unbalanced BCE, probability map supervised on full rather than shrunk polygons, no un-clipping at inference.
- **Data quality.** The scraped set includes off-domain infographics; all 15 scraped test images also exist as files in `train_images/` (excluded from the training JSON).
- **Speed is model-only** on Apple Silicon MPS, not full pipeline or embedded hardware.

### v2 roadmap

| Step | Goal |
|:-:|:--|
| 1 | Faithful DBNet targets: distance-based threshold map, shrunk-polygon probability target, OHEM-balanced BCE, un-clip post-processing. Report precision / recall / H-mean alongside IoU. |
| 2 | Run the CLIP filter on scraped images, de-duplicate, freeze a clean train / val / test split. |
| 3 | End-to-end `inspect.py`: DBNet contours → rotated crops → ShuffleNet V2 → PASS / FAIL per bottle, with full-pipeline latency. |
| 4 | Validate on real bottle images with genuine print defects; add a held-out Stage 2 test split. |
| 5 | Text reading (CRNN + CTC) to verify batch codes and expiry dates. |

