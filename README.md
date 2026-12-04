# End-to-End Intelligent Vision & Agentic RAG Auditing Pipeline

An end-to-end AI/ML engineering pipeline combining **automated Playwright web data curation**, **zero-shot foundation-model labeling (Grounding DINO + SlimSAM)**, **mathematically exact OpenCV affine augmentations**, a **custom PyTorch multi-scale CNN object detector & segmenter trained from scratch**, **TensorBoard / Weights & Biases experiment tracking**, and a **FAISS-backed Agentic RAG Data Auditor with Python tool calling**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Phase 1: Playwright Scraper<br/>155+ High-Res PCB Images"] --> B["Zero-Shot Auto-Labeler<br/>Grounding DINO + SlimSAM"]
    B --> C["COCO JSON + Strict Validator<br/>data/annotations/instances_pcb.json"]
    C --> D["Phase 2: OpenCV Affine Pipeline<br/>& Custom COCOVisionDataset"]
    D --> E["CustomMultiScaleDetector CNN<br/>Manual PyTorch Training Loop"]
    E --> F["TensorBoard & W&B Logs<br/>+ logs/training_metrics.json"]
    C --> G["Phase 3: SentenceTransformer<br/>+ FAISS Vector Store"]
    F --> G
    G --> H["Agentic RAG Auditor<br/>LLM + Python Tool Calling"]
```

---

## Project Structure

| File | Description |
| :--- | :--- |
| [`collect_and_annotate.py`](collect_and_annotate.py) | Playwright Chromium image scraper (`>= 150` unique high-res images), Grounding DINO + optional SlimSAM zero-shot annotation, and strict COCO JSON Schema + geometry validator. |
| [`dataset.py`](dataset.py) | OpenCV preprocessing & augmentation pipeline (letterbox resize, 2D homogeneous affine matrix transforms, horizontal flip, photometric jitter, normalization) and custom PyTorch `COCOVisionDataset` / `DataLoader`. |
| [`train.py`](train.py) | Custom CNN (`CustomMultiScaleDetector`, 4.77M params, zero pre-built backbones), custom multi-task loss (Focal + CIoU + Label-Smoothed CE + Dice/BCE), manual training loop, warmup + cosine LR scheduler, early stopping, and TensorBoard / W&B logging. |
| [`llm_auditor.py`](llm_auditor.py) | FAISS vector store (`all-MiniLM-L6-v2` embeddings) over COCO JSON + training logs, 4 Python analytical tools, and multi-turn tool-calling agent supporting OpenAI/Gemini APIs or local HuggingFace `Qwen/Qwen2.5-0.5B-Instruct`. |
| [`tests/test_pipeline_math.py`](tests/test_pipeline_math.py) | Automated `pytest` verification for affine box/mask synchronization, COCO schema compliance, CNN backpropagation, and RAG analytical tools. |
| [`requirements.txt`](requirements.txt) | Exact pinned versions of all 91 Python dependencies. |

---

## Setup Guide

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

### 2. Optional: Configure Cloud LLM API (Phase 3)
By default, `llm_auditor.py` runs **100% locally** using `Qwen/Qwen2.5-0.5B-Instruct` when no API key is set (`--backend auto`). To use OpenAI or Gemini instead, create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-...
# Or use Gemini via OpenAI-compatible endpoint:
# GEMINI_API_KEY=...
```

---

## Running the End-to-End Pipeline

### Phase 1: Collect >= 150 Images & Auto-Annotate in COCO JSON
```powershell
# Full run with Grounding DINO + SlimSAM (recommended on GPU)
python collect_and_annotate.py --target-count 155

# Fast CPU run with Grounding DINO bounding boxes & polygons
python collect_and_annotate.py --target-count 155 --no-sam --box-threshold 0.18 --text-threshold 0.16

# Validate an existing COCO JSON file
python collect_and_annotate.py --validate-only
```

### Phase 2: Train Custom CNN from Scratch
```powershell
# Train with TensorBoard (default) + W&B offline tracking
$env:WANDB_MODE="offline"
python train.py --epochs 10 --batch-size 8 --image-size 256 --patience 5 --use-wandb

# Launch TensorBoard UI
tensorboard --logdir runs/pcb_detector
```

### Phase 3: Run Agentic RAG Data Auditor
```powershell
# Run the 2-scenario tool-calling demo
python llm_auditor.py --demo --backend local

# Ask a custom natural language audit query
python llm_auditor.py --query "Inspect image pcb_0028.jpg and explain any oversized bounding boxes."
```

### Run Unit Tests
```powershell
python -m pytest -v tests/test_pipeline_math.py
```

---

## Architecture & Mathematical Design Notes

### 1. OpenCV Geometric Synchronization (`dataset.py`)
All spatial augmentations preserve exact correspondence between images, `[x1, y1, x2, y2]` bounding boxes, and `(N, H, W)` binary instance masks:
1. **Letterbox Resize**: Computes isotropic scale $s = \min(W_t / W_o, H_t / H_o)$ and symmetric padding $(p_x, p_y)$. Images use `INTER_AREA`/`INTER_LINEAR`; binary masks use `INTER_NEAREST` to avoid interpolation fringes. Boxes map via $x' = s \cdot x + p_x$.
2. **2D Homogeneous Affine Matrix**: Built explicitly via centered 3x3 matrix composition:
   $$M_{3\times 3} = T_{\text{trans}} \cdot T_{+\text{center}} \cdot T_{\text{shear}} \cdot T_{\text{rot\_scale}} \cdot T_{-\text{center}}$$
   Images warp with `cv2.INTER_LINEAR`, while masks warp with `cv2.INTER_NEAREST`.
3. **Tight Mask-Derived Box Re-Fitting**: Under rotation, transforming only the 4 rectangle corners inflates the axis-aligned bounding box. When a warped binary mask is non-empty, the tight bounding box is recomputed directly from the foreground pixel extrema (`[min(x), min(y), max(x)+1, max(y)+1]`), clipped to canvas bounds, and filtered by minimum pixel dimension (`4 px`) and minimum visibility ratio (`15%`).

### 2. Custom CNN Architecture (`CustomMultiScaleDetector` in `train.py`)
Built purely from `torch.nn` primitives (**4,768,011 parameters**, zero pre-built ResNet/timm/torchvision backbones):
- **`MultiBranchStem` (stride 2, 48 ch)**: Parallel `3x3` and `5x5` convolutions capture fine SMT pin edges alongside wider PCB traces in the very first layer before fusing via a `3x3` Conv-BN-SiLU block.
- **`ResidualSEBlock` (Stages 1-4: 64 -> 112 -> 176 -> 256 ch)**: Two `3x3` Conv-BN-SiLU layers with **Squeeze-and-Excitation (SE)** channel attention (`reduction=4`) and residual `1x1` projection shortcuts. **Stage 2 uses `dilation=2`** in its second block to expand the receptive field at stride 8 (`32x32` grid for `256x256` inputs) without losing spatial resolution needed for small resistors and capacitors.
- **Top-Down Feature Pyramid Neck (FPN)**: `1x1` lateral skip connections fuse deep semantic features (`S4 -> S3 -> S2 -> S1`) to power a **stride-8 anchor-free detection tower** (`obj_head`, `cls_head`, `box_head`) and a **stride-4 -> full-res upsampled foreground mask head**.
- **Multi-Task Loss (`CustomDetectionSegmentationLoss`)**:
  - **Objectness**: Binary Focal Loss ($\alpha=0.25, \gamma=2.0$) to handle severe foreground/background grid sparsity.
  - **Box Regression**: Complete IoU (CIoU) loss + normalized Smooth-L1 loss on center-assigned positive cells.
  - **Classification**: Label-smoothed Cross-Entropy (`label_smoothing=0.05`).
  - **Mask**: Equal-weighted `BCEWithLogits + Soft Dice` loss.

### 3. Agentic RAG & Tool Calling (`llm_auditor.py`)
- **Chunking & Indexing**: Converts COCO metadata, per-category statistics, grouped per-image records, and per-epoch training logs into 35 semantic chunks embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-d) inside a `faiss.IndexFlatIP` cosine-similarity index.
- **Tool Calling**: Exposes 4 Python tools (`compute_bbox_area_and_size_anomalies`, `analyze_class_imbalance`, `inspect_image_annotations`, `analyze_training_dynamics`) with tool-call deduplication and multi-turn synthesis.

---

## Verified End-to-End Demo Run (Logged Outputs)

### Unit Tests (`pytest`)
```text
tests/test_pipeline_math.py::test_letterbox_and_affine_sync_geometry PASSED [ 50%]
tests/test_pipeline_math.py::test_custom_cnn_forward_backward_and_coco_dataset PASSED [100%]
2 passed
```

### Phase 1 Output (`collect_and_annotate.py`)
- Collected **155 unique high-resolution PCB images** (`>= 400x400`) via Playwright Chromium across 8 search queries (`279` candidate URLs filtered and deduplicated by SHA-256).
- Annotated all **155 images** in **414.3s** on CPU using `IDEA-Research/grounding-dino-tiny`, producing **979 validated COCO annotations**:
```json
{
  "valid": true,
  "num_images": 155,
  "num_annotated_images": 155,
  "num_annotations": 979,
  "num_categories": 5,
  "class_distribution": {
    "circuit board": 254,
    "microchip": 313,
    "capacitor": 267,
    "resistor": 77,
    "connector": 68
  }
}
```

### Phase 2 Training Output (`train.py`)
Trained `CustomMultiScaleDetector` (4,768,011 parameters, 124 train / 31 val split, `image_size=256`, `batch_size=8`, TensorBoard + W&B offline logging, sample overlays saved in `logs/epoch_visuals/`):
```text
Epoch 01/10 | lr=0.00150 | train_loss=521.1033 | val_loss=26781.0178 | mIoU=0.217 | dice=0.554 | f1@0.5=0.100 | 49.5s [BEST]
Epoch 02/10 | lr=0.00150 | train_loss=8.7310   | val_loss=10.6083    | mIoU=0.048 | dice=0.869 | f1@0.5=0.000 | 48.6s [BEST]
Epoch 03/10 | lr=0.00144 | train_loss=8.1484   | val_loss=7.9139     | mIoU=0.089 | dice=0.867 | f1@0.5=0.007 | 46.9s [BEST]
Epoch 04/10 | lr=0.00128 | train_loss=7.7226   | val_loss=17.7766    | mIoU=0.300 | dice=0.873 | f1@0.5=0.185 | 49.7s
Epoch 05/10 | lr=0.00104 | train_loss=6.9889   | val_loss=13.5138    | mIoU=0.289 | dice=0.871 | f1@0.5=0.197 | 49.1s
Epoch 06/10 | lr=0.00075 | train_loss=6.6895   | val_loss=20.1105    | mIoU=0.201 | dice=0.844 | f1@0.5=0.090 | 52.1s
Epoch 07/10 | lr=0.00046 | train_loss=6.6225   | val_loss=10.4096    | mIoU=0.273 | dice=0.826 | f1@0.5=0.169 | 49.6s
Epoch 08/10 | lr=0.00022 | train_loss=6.3556   | val_loss=8.3696     | mIoU=0.272 | dice=0.893 | f1@0.5=0.164 | 49.3s
Early stopping triggered at epoch 8 (best epoch=3, best_val_loss=7.9139).
```

### Phase 3 RAG + Tool-Calling Audit Output (`llm_auditor.py --demo --backend local`)
Indexed **35 chunks** into FAISS (`dim=384`) and executed two distinct tool-calling audit scenarios (full transcript in [`logs/rag_audit_demo.json`](logs/rag_audit_demo.json)):

**Scenario 1 — Geometry & Small-Box Audit**
- **Retrieved Chunks**: `coco_overview` (`sim=0.7104`), `images_145_to_152` (`0.4072`), `images_57_to_64` (`0.4014`), `images_121_to_128` (`0.3972`), `images_33_to_40` (`0.3964`)
- **Tool Executed**: `compute_bbox_area_and_size_anomalies({})`
  - `total_images`: `155`, `images_without_annotations_count`: `0`, `total_annotations`: `979`
  - `bbox_area_px_stats`: `min=2386.89`, `p5=13629.14`, `median=239453.24`, `mean=839653.32`, `max=32619830.39`
  - `oversized_box_count` (`> 92%` image area): `159`, `extreme_aspect_count`: `2` (`pcb_0152.jpg` aspect `9.29`, `pcb_0007.jpg` aspect `8.56`)

**Scenario 2 — Class Imbalance & Training Dynamics Audit**
- **Retrieved Chunks**: `epoch_5` (`sim=0.3918`), `epoch_2` (`0.3906`), `epoch_4` (`0.3884`), `epoch_3` (`0.3861`), `epoch_1` (`0.3795`)
- **Tool Executed**: `analyze_class_imbalance({})`
  - `most_frequent_class`: `microchip (313, 31.97%)`
  - `least_frequent_class`: `connector (68, 6.95%)`
  - `imbalance_ratio_max_to_min_nonzero`: `4.6`
  - Full per-class breakdown: `microchip` (313), `capacitor` (267), `circuit board` (254), `resistor` (77), `connector` (68)
