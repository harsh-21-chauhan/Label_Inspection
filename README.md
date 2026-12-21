# Industrial Bottle Label Text Localization & Print Defect Detection

**Research Internship, Pennsylvania State University (USA)**

A cold-start industrial vision problem: inspect printed text on curved, glossy bottle labels when no public dataset of real print defects exists.
This repo builds the data (CLIP-curated curved-text images + an OpenCV defect-synthesis engine) and a two-stage lightweight pipeline: **DBNet** to localize curved text, **ShuffleNet V2** to classify each text patch as PASS / DEFECT.

### Key Results

All numbers below were re-measured from the saved checkpoints (`outputs/*.pth`) with the repo's own evaluation code. Speeds are **model forward pass only** (batch 1, no pre/post-processing) on Apple Silicon (PyTorch MPS).

| Task | Model | Setup | Key metric | Speed |
|---|---|---|---|---|
| Print-defect classification | ShuffleNet V2 1.0x (1.26 M params, 4.95 MB) | 240 held-out patches: 60 normal + 180 synthetic defective | **Precision 92.9%, Recall 86.7%, F1 0.897**, Accuracy 85.0% | **6.4 to 6.8 ms / patch** at 224x224 (~150 FPS) |
| Curved-text localization | DBNet, ResNet-18 + FPN (12.3 M params) | 63 curated test images | Pixel IoU: **peak 0.53**, mean 0.08 (early-stage, see Limitations) | ~35 ms / image at 640x640 |
| Domain curation | CLIP ViT-B/32, zero-shot | 3,055 CTW1500 + Total-Text images | 415 packaging-relevant images kept (13.6%) | offline |
| Rejected baseline | Mask R-CNN R50-FPN | architecture + 1-epoch proof of concept | 43.9 M params (3.6x DBNet) | not benchmarked (untrained proof of concept) |

---

## 1. System Architecture & Iterative Design Decisions

```
  CTW1500 + Total-Text                     Web-scraped product photos
  (curved scene text, polygons)            (Bing crawl + EasyOCR auto-labels)
            |                                          |
            v                                          |
  CLIP ViT-B/32 zero-shot filter                       |
  score = mean_sim(6 packaging prompts)                |
        - mean_sim(6 street/scene prompts)             |
  keep if score > 0.020                                |
            |                                          |
            +--------------------+---------------------+
                                 v
              Curated COCO-polygon set: 270 train / 63 test images
                    |                                  |
                    v                                  v
   STAGE 1: DBNet (640x640 input)         Ground-truth text boxes -> 300 crops (224x224)
   ResNet-18 -> FPN (4 scales, 256 ch)                 |
   -> DB head: P (prob), T (threshold)                 v
   B = 1 / (1 + exp(-50 * (P - T)))       Synthetic Morphological Defect Engine (OpenCV)
                    |                     normal | missing | blur | adhesion  -> 1,200 patches
                    v                                  |
          text-region contours  - - - - - - - ->  STAGE 2: ShuffleNet V2 (1.0x)
                              (planned v2 hand-off)    PASS / DEFECT + confidence
```

> The two stages are trained and evaluated **independently** today. ShuffleNet V2 is fed ground-truth crops; feeding it DBNet's crops end-to-end is the v2 milestone (see Limitations).

### Why each iteration happened

| Iteration | Files | What it does | Why it was replaced |
|---|---|---|---|
| Classical CV + OCR | `preprocessing.py`, `part2_localization.py`, `ocr.py`, `part2_ocr.py` | CLAHE, Otsu / adaptive thresholding, morphological closing, contour boxes, Tesseract (`--psm 7`) per box | Global/adaptive thresholds and axis-aligned contours break on curved multi-line text, glare and printing flaws; Tesseract reads text but does not judge print quality |
| Geometric alignment | `part2_sift_alignment.py` | SIFT keypoints, FLANN 2-NN, Lowe ratio 0.7, RANSAC homography to a template | Needs textured, near-identical labels and is too slow for line speed; kept only as a data-creation tool |
| Two-stage segmentation | `part4_text_detection_*.py` | Mask R-CNN R50-FPN, 2 classes (bg / text), polygon masks | 43.9 M params and RPN + RoI heads: instance segmentation is more than needed (we only need "where is text"), and too heavy for edge throughput |
| One-stage localization (final Stage 1) | `part5_dbnet_*.py` | DBNet with ResNet-18 + FPN and differentiable binarization | Kept: 12.3 M params, one forward pass, segmentation output handles curved text |
| Lightweight classification (final Stage 2) | `model.py`, `dataset.py`, `train.py`, `test_shufflenet.py` | ShuffleNet V2 1.0x (depthwise separable conv + channel shuffle), ImageNet init | Kept: ~6.5 ms per patch; works only on tight text crops, which is why Stage 1 exists |

---

## 2. Dataset Curation & Cold-Start Defect Synthesis

**Domain filtering with CLIP** (`clip_filter_dataset.py`). Public curved-text datasets are mostly storefronts and street signs. Each image is embedded with CLIP ViT-B/32 and scored as

`score = mean cos-sim(image, 6 positive prompts) - mean cos-sim(image, 6 negative prompts)`

Positive prompts describe product labels, bottles, cans and packaging; negative prompts describe storefronts, billboards, road signs, rooms, pedestrians and documents. Images with `score > 0.020` are kept, and their polygon annotations are converted to COCO format. Result (from the saved `all_scores.csv` files): CTW1500 167 / 1,500 kept (11.1%), Total-Text 248 / 1,555 kept (15.9%).

**Web-scraped labels** (`colab_label_scraper_and_annotator.py`, Colab T4). 10 product-label search queries x 25 images via Bing, auto-annotated with EasyOCR (kept if at least 2 detections with confidence >= 0.15). 77 images survived.

**Merge** (`merge_datasets.py`) re-indexes all three sources into one COCO set with source-prefixed filenames (`ctw_`, `tt_`, `scraped_`). The training/evaluation splits used by DBNet are `train_bottles_curated.json` (270 images, 3,475 text polygons: 95 CTW1500 / 113 Total-Text / 62 scraped) and `test_bottles_curated.json` (63 images, 1,259 polygons: 15 / 33 / 15).

**Defect synthesis for Stage 2** (`generate_defect_dataset.py`). 300 ground-truth text regions (min 25x12 px, 10% padding, seed 42) are cropped from the training images, resized to 224x224, and each crop produces 1 normal + 3 defective patches. For dark ink on a light label, a max-filter (`dilate`) eats strokes and a min-filter (`erode`) fattens them:

| Defect mode | Physical cause it mimics | OpenCV operation (exact) |
|---|---|---|
| Missing Code | clogged nozzle, faint print | `cv2.dilate`, 5x5 rect kernel, 1 iteration |
| Blurred Code | ink spread, defocus | `cv2.dilate` 3x3 rect, then `cv2.GaussianBlur` 5x5, sigma 1.2 |
| Code Adhesion | excess ink, bridged characters | `cv2.erode`, 4x4 rect kernel, 1 iteration |

Every 5th crop goes to validation, and a crop's normal and defective versions always land in the same split, so no variant of a validation crop is seen in training. Result: **1,200 patches = 960 train (240 normal / 720 defective) + 240 val (60 / 180)**.

Earlier variants are kept for traceability: `part2_defect_synthesis.py` (whole-image 7x7 dilation x2, 3x3 dilation, 4x4 opening) and `part3_data_augmentation.py` (defects blended only inside text polygons via `np.where(mask > 0, defective, original)`, applied to full CTW1500, producing the `outputs/ctw1500_augmented/` cache).

**Stage 1 augmentation** (`part5_dbnet_dataset.py`) is on-the-fly, with 3 variants per image per epoch: clean; lighting jitter (`alpha` in [0.80, 1.25], `beta` in [-18, 18]) + Gaussian blur (k in {3, 5}, sigma in [0.6, 1.4]); or a random 3x3 dilate / 3x3 erode / 3x3 median blur + contrast jitter ([0.85, 1.15]).

---

## 3. Loss Functions & Evaluation Metrics (and why they fit)

### Stage 1: DBNet (curved text localization)

**Differentiable binarization** (`part5_dbnet_model.py`):

```
B = 1 / (1 + exp(-k * (P - T))),   k = 50
```

`P` is the per-pixel text probability, `T` a learned per-pixel threshold. A hard `P > 0.5` step has zero gradient, so a fixed threshold cannot be learned. The steep sigmoid is differentiable, so the network learns *where* the cut-off should be. On a curved, glossy label that matters: a specular highlight or shadow shifts local contrast, and a locally learned `T` can adapt where one global threshold (the classical baseline) fails.

**Training loss** (`part5_dbnet_train.py`):

```
L = L_prob (BCE on P) + 1.0 * L_binary (BCE on B) + 10.0 * L_thresh (L1 on T, masked to text polygons)
```

Threshold targets come from Vatti-clipped (`pyclipper`) shrunk polygons: 0.7 in the outer border band, 0.3 inside the shrunk core (shrink ratio 0.4). The 10x weight on `L_thresh` (the beta = 10 from the original DB paper) pushes the model to get text *boundaries* right, which is exactly where adjacent curved lines merge or split. Optimizer: Adam, lr 1e-3, weight decay 1e-4, batch 4, 640x640, ImageNet-initialized ResNet-18.

**Metric: pixel-level IoU** (`part5_dbnet_test.py`), between the predicted text mask (post-processed: 5x5 Gaussian smoothing, adaptive threshold `max(0.40, mean + 0.8 * std)`, 7x3 morphological closing) and the filled ground-truth polygons.
- **Not pixel accuracy:** background is ~77% of pixels on this test set (measured from the GT masks), so predicting "no text" everywhere already scores ~77% accuracy while finding nothing.
- **Not axis-aligned box IoU:** curved and rotated text has boxes full of background, so box IoU rewards sloppy masks. Pixel IoU scores the actual text shape.

### Stage 2: ShuffleNet V2 (binary defect classification)

**Training loss: inverse-frequency weighted cross-entropy** (`train.py`). With 240 normal vs 720 defective patches (1:3), plain cross-entropy is minimized by leaning toward "defect", which inflates false rejections. Weights are `w_c = N / (num_classes * n_c)`: **2.0 for normal, 0.67 for defective**, so both classes contribute equally to the loss. Optimizer: SGD, lr 0.01, momentum 0.9, weight decay 5e-5, cosine annealing, batch 16, input 224x224 with flip (p = 0.3) and color jitter (0.15).

**Evaluation metrics** (`test_shufflenet.py`, 240 validation patches):

| Metric | Value | Why it is tracked on a production line |
|---|---|---|
| Precision (defect) | **92.9%** | 1 - precision = share of rejections that were actually good bottles (wasted product, false alarms) |
| Recall (defect) | **86.7%** (156 / 180) | Share of defective labels actually caught; misses ship to customers |
| Specificity (normal) | 80.0% (48 / 60) | Pass rate for good labels; drives production yield |
| Accuracy | 85.0% | Reported for completeness. Misleading under 1:3 imbalance: "always defect" already scores 75% |
| F1 | **0.897** | Balanced precision/recall summary that does not reward the majority class |
| F2 | 0.878 | Weights recall 2x as much as precision: in zero-defect manufacturing, shipping a bad label costs far more than re-inspecting a false alarm |
| Per-defect recall | Blur 100% (60/60), Missing 90% (54/60), **Adhesion 70% (42/60)** | Shows which physical failure is hardest. Adhesion (thickened strokes) looks most like bold normal print |
| Latency / throughput | 6.4 to 6.8 ms per patch, ~150 FPS (~9,000 patches / min) | Conveyor feasibility. This is the 224x224 ShuffleNet forward pass on Apple Silicon MPS only (no crop extraction, no DBNet) |

Confusion matrix: TN 48, FP 12, TP 156, FN 24.

---

## 4. Visual Results

**Stage 2: ShuffleNet V2 on held-out validation patches** (border/banner = prediction; bottom line = ground truth and correct/mismatch):

![ShuffleNet V2 inspection montage](outputs/shufflenet_test_results/inspection_montage.jpg)

**Stage 1: DBNet detections (green contours) and probability heatmaps**, the two best-scoring test images:

| Detected text regions | Probability heatmap |
|---|---|
| ![DBNet detection, IoU 0.53](outputs/dbnet_test_results/detected_scraped_bottle_label_0005.jpg) | ![DBNet heatmap](outputs/dbnet_test_results/heatmap_scraped_bottle_label_0005.jpg) |
| ![DBNet detection, IoU 0.34](outputs/dbnet_test_results/detected_scraped_bottle_label_0002.jpg) | ![DBNet heatmap](outputs/dbnet_test_results/heatmap_scraped_bottle_label_0002.jpg) |

Pixel IoU 0.53 (top) and 0.34 (bottom). Both are web-scraped infographics rather than bottles, and the model still fires on some non-text icons. On real product labels from CTW1500 the probability map is mostly flat, e.g. [this beer label](outputs/dbnet_test_results/detected_ctw_1077.jpg) gets no detection. This is the main gap the v2 roadmap targets.

---

## 5. Repository Structure & Quickstart

```
clip_filter_dataset.py                 CLIP zero-shot domain filter (Total-Text loader)
colab_label_scraper_and_annotator.*    Bing scraper + EasyOCR auto-annotation (Colab)
merge_datasets.py                      Merge CTW1500 / Total-Text / scraped into one COCO set
generate_defect_dataset.py             300 GT crops -> 1,200 normal/defective patches
model.py | dataset.py | train.py       Stage 2: ShuffleNet V2 model, loaders, training
test_shufflenet.py                     Stage 2 metrics, per-defect recall, latency, montage
part5_dbnet_model.py                   Stage 1: ResNet-18 + FPN + DB head
part5_dbnet_dataset.py                 Polygon -> probability / threshold maps, augmentation
part5_dbnet_train.py | part5_dbnet_test.py   Stage 1 training and IoU evaluation
part2_*.py, ocr.py, preprocessing.py   Classical baselines (thresholding, SIFT, Tesseract)
part3_data_augmentation.py             Polygon-masked defect blending on full CTW1500
part4_text_detection_*.py              Mask R-CNN baseline
data/                                  Curated datasets (COCO JSON) + defect_dataset/
outputs/                               Result images (checkpoints *.pth are git-ignored)
```

**Setup** (verified with Python 3.11, PyTorch 2.10, torchvision 0.25):

```bash
conda create -n label-inspect python=3.11 -y && conda activate label-inspect
pip install torch torchvision opencv-python numpy pillow shapely pyclipper
# optional, data curation / baselines only:
pip install git+https://github.com/openai/CLIP.git pytesseract
```

Checkpoints are not committed, so train before evaluating. The curated data (`data/curated_dataset/`, `data/defect_dataset/`) is in the repo. Run all commands from the repo root.

```bash
# Stage 2: ShuffleNet V2 defect classifier
python generate_defect_dataset.py                       # rebuild data/defect_dataset (deterministic, seed 42)
python train.py --epochs 10 --batch_size 16 --lr 0.01   # -> outputs/shufflenet_trained.pth (best val acc)
python test_shufflenet.py                               # metrics + outputs/shufflenet_test_results/

# Stage 1: DBNet text localizer
python part5_dbnet_train.py --epochs 5 --batch_size 4 --lr 0.001 --save_path outputs/dbnet_trained.pth
python part5_dbnet_test.py                              # IoU on first 15 test images + detected_/heatmap_ overlays

# Data curation (needs the raw Total-Text download in data/Total-Text/)
python clip_filter_dataset.py --threshold 0.020 --data_dir data/Total-Text --output_dir data/Total-Text_filtered
python merge_datasets.py                                # -> data/curated_dataset/annotations/*_merged.json
```

Note: `test_shufflenet.py` and `part5_dbnet_test.py` take no CLI flags and overwrite their output folders. Training/test scripts read `*_bottles_curated.json` (a curated subset of the `*_merged.json` files); the script that produced that subset is not in the repo yet.

---

## 6. Current Limitations & Planned v2 Roadmap

**Limitations (stated plainly):**
- **Synthetic defects only.** The classifier is trained and validated on 1,200 morphologically perturbed patches, not real factory defect images. The blur defect includes a Gaussian blur, which is an easy shortcut (100% recall), so real-world recall will be lower.
- **No separate test set for Stage 2.** The checkpoint is selected by best validation accuracy on the same 240 patches that are reported. In addition, 29 source images contribute different text crops to both train and val.
- **Stages are not chained yet.** DBNet and ShuffleNet V2 are evaluated separately; there is no end-to-end inference script.
- **Stage 1 is early-stage.** Pixel IoU peaks at 0.53 but averages 0.08 over the 63 test images (0.13 on the 15 that `part5_dbnet_test.py` evaluates). The DBNet implementation is simplified relative to the paper: constant 0.7 / 0.3 threshold targets instead of distance-based ones, unbalanced BCE (no hard-negative mining), the probability map is supervised on full rather than shrunk polygons, and inference does no polygon un-clipping.
- **Data quality.** EasyOCR-based filtering let off-domain infographics into the scraped set (all 15 scraped test images are "types of energy" charts and are byte-identical to files in `train_images/`, though they are excluded from the training JSON). The scraped set needs the same CLIP filter as the public datasets.
- **Speed numbers are model-only** on Apple Silicon MPS, not full-pipeline or embedded-device measurements.

**v2 roadmap:**
1. Faithful DBNet targets (distance-based threshold map, shrunk-polygon probability target, OHEM-balanced BCE, un-clip post-processing) and longer training; report precision/recall/H-mean alongside pixel IoU.
2. Run the CLIP filter on scraped images, remove duplicates, and freeze a clean train / val / test split.
3. End-to-end `inspect.py`: DBNet contours -> rotated crops -> ShuffleNet V2 -> PASS / FAIL per bottle, with full-pipeline latency.
4. Validate on real bottle images with genuine print defects, and add a held-out test split for Stage 2.
5. Text reading (CRNN + CTC) to verify batch codes and expiry dates, not just print quality.
