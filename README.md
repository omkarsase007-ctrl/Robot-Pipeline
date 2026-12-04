# Robotic-Arm Detection Pipeline: Auto-Labelling, Custom CNN, RAG Auditor

An end-to-end pipeline: scrape images, label them automatically with a foundation model, train a CNN I wrote from scratch, then audit the dataset and training run with an LLM that can retrieve context and call tools.

> **Status:** replace every `TODO` block below with output from your own run before submitting.

## Layout

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO (+ optional SAM) labelling, COCO writer and validator |
| `dataset.py` | COCO `Dataset` written from scratch, plus all OpenCV preprocessing |
| `train.py` | Custom CNN, loss, manual training loop, scheduler, early stopping, W&B / TensorBoard |
| `llm_auditor.py` | Chunking, ChromaDB retrieval, tool-calling agent, demo queries |
| `tests/` | Unit tests for geometry, COCO validation and the auditor tools |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
export ANTHROPIC_API_KEY=...          # only needed for llm_auditor.py
pytest                                # about 50 tests, no GPU or network needed
```

Edit `USER_AGENT` in `collect_and_annotate.py` to include your contact email. Wikimedia asks scrapers to identify themselves.

## Running it

```bash
# Phase 1
python collect_and_annotate.py scrape   --target 180
python collect_and_annotate.py annotate --with-sam          # --with-sam is optional
python collect_and_annotate.py validate --ann data/annotations.json --images-dir data/images

# Phase 2
python train.py --epochs 60 --tracker tensorboard            # or --tracker wandb
tensorboard --logdir outputs/tb

# Phase 3
python llm_auditor.py --demo                                 # writes outputs/audit_demo.md
python llm_auditor.py --query "Which class is under-represented?"
python llm_auditor.py --tools-only                           # tools without an LLM
```

## Phase 1: Collection and auto-labelling

**Source and class choice.** I scraped industrial robot arm photos from Wikimedia Commons because the images are openly licensed and the site tolerates polite scraping (1 s delay, identifying User-Agent). Classes are `robotic arm`, `gripper`, `robot base`. Multiple classes make the class-balance audit meaningful.

**Cleaning.** Images shorter than 600 px on the short side are rejected, large ones are downscaled to 1600 px, and near-duplicates are removed with a 64-bit difference hash (Hamming distance <= 4). A `manifest.json` records the source page of every image.

**Labelling.** Grounding DINO (tiny) is prompted with the class names. Detections are clipped to the image, tiny boxes (< 4 px) are dropped, and per-class NMS removes duplicates. With `--with-sam`, each box prompts SAM to produce a mask, stored as a COCO polygon. The DINO confidence is stored in a non-standard `score` field.

**Validation.** `validate_coco` checks required keys, unique ids, valid image and category references, positive in-bounds boxes, well-formed polygons, and that image files exist. `annotate` refuses to write a file that fails validation, and `validate` also loads the file with `pycocotools` as a reference check.

**Important caveat.** These labels are zero-shot pseudo-labels, not human ground truth. They contain mistakes, and the mAP in Phase 2 measures agreement with them.

TODO: paste real numbers here, for example: images collected, annotations per class, `validate` output.

```
<paste output of: python collect_and_annotate.py validate ...>
```

## Preprocessing and geometry (`dataset.py`)

Every geometric step (letterbox resize, random affine, horizontal flip) is a 3x3 matrix in continuous pixel coordinates. The matrices are multiplied together and applied once:

- the image and masks go through `cv2.warpAffine` (bilinear for images, nearest-neighbour for masks),
- the boxes go through the same matrix: all four corners are transformed and the axis-aligned hull is taken.

Applying one composed matrix means a single resampling step and no way for image, boxes and masks to disagree.

Details I took care over:

- **Half-pixel convention.** COCO boxes treat pixel `i` as covering `[i, i+1)`, while OpenCV puts pixel centres at integer coordinates. The matrix given to OpenCV is `T(-0.5) @ M @ T(+0.5)`, so the image and boxes line up.
- **Rotation inflates boxes.** The hull of a rotated box is bigger than the object. When masks exist, the final box is the tight box of the warped mask.
- **Visibility filter.** A box is dropped if less than 25% of its transformed area is still on the canvas, or if the clipped box is thinner than 2 px. Boxes with an empty mask after warping are dropped too.
- **Reproducible augmentation.** Randomness comes from `default_rng([seed, epoch, index])`, so results don't depend on the number of DataLoader workers.

The tests in `tests/test_geometry.py` check this independently: they warp a rectangular mask with OpenCV and compare its tight box to the analytically transformed box over 25 random affines, with and without flips.

## Phase 2: Model and training

### Architecture (`TinyDetNet`, about 4.2M parameters for 3 classes)

| Stage | Output stride | Channels | Blocks |
|---|---|---|---|
| Stem (3x3 conv, stride 2) | 2 | 32 | 1 conv |
| Stage 1 | 4 | 64 | 1 residual |
| Stage 2 | 8 | 128 | 2 residual |
| Stage 3 | 16 | 256 | 2 residual |
| Stage 4 (dilation 2) | 16 | 256 | 1 residual |
| Head | 16 | 5 + C | 3x3 conv, then 1x1 conv |

The 4.2M figure comes from summing the layer shapes by hand for 3 classes (about 4.16M). TODO: confirm it matches the count `train.py` prints.

**Why these choices**

- **Depth and width.** About fifteen convolutional layers, with most parameters in the two 256-channel stages. That is generous for a few hundred images, so overfitting is the main risk. I counter it with heavy affine augmentation, weight decay, gradient clipping and early stopping rather than by shrinking the network. If validation loss diverges early, the first thing to try is `widths=(24, 48, 96, 192)` in `TinyDetNet`.
- **3x3 kernels.** Two stacked 3x3 convs cover the same area as one 5x5 with fewer parameters and an extra non-linearity.
- **Skip connections.** They keep gradients flowing and let each block learn a correction to its input. Where shape changes, a 1x1 strided conv projects the skip path.
- **Dilated final stage.** Dilation 2 widens the receptive field without lowering resolution, which matters because arms can span most of the frame.
- **Stride 16, single scale.** A 320 px input gives a 20x20 grid. Objects here are mostly large, so I skipped an FPN. This is the main limitation for small objects.
- **BatchNorm + SiLU, Kaiming init.** Standard for stable training from scratch. The objectness bias starts at -4.6 (about 1% prior) so the focal loss isn't swamped by background cells at the start.

### Detection head and loss

Each cell predicts one objectness logit, four distances (left, top, right, bottom) from the cell centre through a softplus, and class logits. A cell is positive for a ground-truth box if its centre lies inside the box and within 1.5 strides of the box centre. Every box gets at least its centre cell, and if two boxes claim a cell, the smaller wins.

Loss = 1.0 * focal(objectness) + 1.0 * cross-entropy(class, positives only) + 2.0 * GIoU(box, positives only), all normalised by the number of positives.

### Training loop

Manual loop with `AdamW`, `OneCycleLR` (stepped per batch), gradient clipping at 1.0, explicit device placement, `zero_grad(set_to_none=True)`, and early stopping on validation loss. The best checkpoint is saved to `outputs/best.pt`. Seeds, `cudnn.deterministic`, and `use_deterministic_algorithms(warn_only=True)` are set for reproducibility. The train/validation split is deterministic given the seed.

Each epoch logs loss curves, validation mAP@0.5, learning rate, and eight augmented training images with their boxes drawn. Epoch metrics are also appended to `outputs/metrics.jsonl`, which the auditor reads.

TODO: paste your real training results.

```
<paste the last ~10 lines of train.py output>
```

TODO: add a screenshot of your W&B or TensorBoard curves and an augmented-sample grid.

## Phase 3: RAG auditor

**Ingestion.** The COCO JSON becomes one chunk per image, one per category (area and aspect-ratio statistics), and one global overview. `metrics.jsonl` becomes one chunk per epoch plus a run summary. Chunks are embedded with `all-MiniLM-L6-v2` and stored in a persistent ChromaDB collection (cosine distance).

**Query flow.** The top-8 chunks for the question are given to Claude as grounding context. Claude can also call tools:

| Tool | What it computes |
|---|---|
| `find_small_boxes` | Boxes below a relative-area or pixel-size threshold, smallest first |
| `class_balance` | Per-class counts, shares, max/min ratio, empty classes |
| `bbox_statistics` | Area, aspect-ratio and boxes-per-image distributions, optionally per class |
| `training_diagnostics` | Best epoch, final gap, mAP, overfitting check |

Retrieval gives the model context, but chunks are only a sample. Anything that needs a dataset-wide number goes through a tool, and the system prompt says so. The provider call is isolated in `answer_question`, so swapping the LLM means changing one function.

TODO: paste `outputs/audit_demo.md` here. It shows the question, retrieved chunk ids, each tool call with its output, and the final answer for three scenarios (small boxes, class balance, overfitting).

## Limitations

- Labels are pseudo-labels, so metrics reflect agreement with Grounding DINO, not real accuracy.
- Single-scale stride-16 head: weak on small objects.
- Training set is small, so expect high variance between runs.
- The scraper's CSS selectors target Wikimedia Commons' current search markup and may need adjusting if the site changes.
- Check the licence of any image you redistribute; `manifest.json` records each source page.

## Reproducibility

Pinned `requirements.txt` (plus `requirements.lock.txt` from `pip freeze`), fixed seeds, deterministic split, seeded augmentation, and `outputs/config.json` written at the start of every run.
