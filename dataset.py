"""Custom COCO dataset and geometry-safe OpenCV preprocessing.

Design notes
------------
* Every geometric operation (letterbox resize, random affine, horizontal flip)
  is expressed as a 3x3 matrix in *continuous* pixel coordinates, where pixel
  ``i`` covers ``[i, i+1)`` -- the same convention COCO boxes use.
* The matrices are composed first, then applied ONCE: ``cv2.warpAffine`` for
  the image and masks, a corner transform for the boxes. One resampling step
  means no compounding interpolation blur, and image/boxes/masks cannot drift
  apart because they all derive from the same matrix.
* ``cv2.warpAffine`` assumes pixel centres sit at integer coordinates, so the
  matrix handed to OpenCV is conjugated by a half-pixel shift
  (see :func:`to_cv_matrix`).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PAD_VALUE = 114  # grey letterbox padding


# --------------------------------------------------------------------------- #
# Matrices (all 3x3, float64, continuous pixel coordinates)
# --------------------------------------------------------------------------- #
def translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def letterbox_matrix(h: int, w: int, size: int) -> np.ndarray:
    """Scale to fit inside ``size x size`` keeping aspect ratio, centre, pad."""
    scale = min(size / h, size / w)
    dx = (size - w * scale) / 2.0
    dy = (size - h * scale) / 2.0
    return np.array([[scale, 0, dx], [0, scale, dy], [0, 0, 1]], dtype=np.float64)


def hflip_matrix(size: int) -> np.ndarray:
    return np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


def random_affine_matrix(
    rng: np.random.Generator,
    size: int,
    degrees: float = 10.0,
    scale: Tuple[float, float] = (0.8, 1.2),
    translate: float = 0.1,
    shear: float = 3.0,
) -> np.ndarray:
    """Random rotation + shear + scale + translation about the canvas centre."""
    c = size / 2.0
    a = np.deg2rad(rng.uniform(-degrees, degrees))
    s = rng.uniform(*scale)
    shx = np.tan(np.deg2rad(rng.uniform(-shear, shear)))
    shy = np.tan(np.deg2rad(rng.uniform(-shear, shear)))
    tx = rng.uniform(-translate, translate) * size
    ty = rng.uniform(-translate, translate) * size

    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    shr = np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1]])
    scl = np.diag([s, s, 1.0])
    return translation_matrix(c + tx, c + ty) @ rot @ shr @ scl @ translation_matrix(-c, -c)


def to_cv_matrix(m: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate matrix to OpenCV's pixel-centre convention.

    p_cont = p_pix + 0.5   =>   M_cv = T(-0.5) @ M @ T(+0.5)
    """
    return translation_matrix(-0.5, -0.5) @ m @ translation_matrix(0.5, 0.5)


# --------------------------------------------------------------------------- #
# Applying a matrix
# --------------------------------------------------------------------------- #
def warp_image(img: np.ndarray, m: np.ndarray, size: int, interpolation: int, border) -> np.ndarray:
    return cv2.warpAffine(
        img,
        to_cv_matrix(m)[:2],
        (size, size),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def transform_boxes(boxes: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Transform xyxy boxes: map the 4 corners, take the axis-aligned hull.

    Under rotation/shear the hull is larger than the true object; when masks
    are available the caller replaces it with the tight mask box.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes.astype(np.float32)
    x1, y1, x2, y2 = boxes.T
    pts = np.stack(
        [
            np.stack([x1, y1], 1),
            np.stack([x2, y1], 1),
            np.stack([x2, y2], 1),
            np.stack([x1, y2], 1),
        ],
        1,
    )  # (N, 4, 2)
    homo = np.concatenate([pts, np.ones((len(boxes), 4, 1))], axis=-1)  # (N, 4, 3)
    out = homo @ m.T
    xs, ys = out[..., 0], out[..., 1]
    return np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], axis=1).astype(np.float32)


def clip_boxes(boxes: np.ndarray, size: int) -> np.ndarray:
    return np.clip(boxes, 0, size).astype(np.float32)


def box_area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def mask_to_box(mask: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def polygons_to_mask(segmentation, h: int, w: int) -> np.ndarray:
    """Rasterise COCO polygon segmentation (list of flat [x, y, ...] lists)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in segmentation:
        pts = np.round(np.asarray(poly, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    return mask


def transform_sample(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    masks: Optional[np.ndarray],
    m: np.ndarray,
    out_size: int,
    min_visibility: float = 0.25,
    min_size: float = 2.0,
):
    """Apply ``m`` to image, boxes and (optionally) masks consistently.

    A box is dropped if less than ``min_visibility`` of its (transformed) area
    stays inside the canvas, or if the clipped box is thinner than ``min_size``.
    """
    out_img = warp_image(image, m, out_size, cv2.INTER_LINEAR, (PAD_VALUE,) * 3)
    raw = transform_boxes(boxes, m)
    clipped = clip_boxes(raw, out_size)
    visibility = box_area(clipped) / np.maximum(box_area(raw), 1e-6)
    wh = clipped[:, 2:] - clipped[:, :2]
    keep = (visibility >= min_visibility) & (wh[:, 0] >= min_size) & (wh[:, 1] >= min_size)

    if masks is None:
        return out_img, clipped[keep], labels[keep], None

    if len(masks) == 0:
        return out_img, clipped[keep], labels[keep], np.zeros((0, out_size, out_size), np.uint8)
    warped = np.stack([warp_image(mk, m, out_size, cv2.INTER_NEAREST, 0) for mk in masks])
    final = clipped.copy()
    for i in np.nonzero(keep)[0]:
        tight = mask_to_box(warped[i])
        if tight is None:
            keep[i] = False
        else:
            final[i] = tight
    return out_img, final[keep], labels[keep], warped[keep]


def jitter_colour(img: np.ndarray, rng: np.random.Generator, brightness=0.2, contrast=0.2) -> np.ndarray:
    alpha = 1.0 + rng.uniform(-contrast, contrast)
    beta = 255.0 * rng.uniform(-brightness, brightness) * 0.5
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def normalize(img: np.ndarray, mean=MEAN, std=STD) -> np.ndarray:
    """uint8 HWC RGB -> float32 CHW, scaled to [0,1] then standardised."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def to_uint8(image_chw, mean=MEAN, std=STD) -> np.ndarray:
    """Inverse of :func:`normalize` (accepts a tensor or ndarray)."""
    x = np.asarray(image_chw, dtype=np.float32).transpose(1, 2, 0)
    x = x * np.asarray(std, np.float32) + np.asarray(mean, np.float32)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def draw_boxes(img_rgb: np.ndarray, boxes, labels, names: Sequence[str], scores=None) -> np.ndarray:
    out = np.ascontiguousarray(img_rgb.copy())
    for i, (b, l) in enumerate(zip(np.asarray(boxes), np.asarray(labels))):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = names[int(l)] if int(l) < len(names) else str(int(l))
        if scores is not None:
            text += f" {float(scores[i]):.2f}"
        cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def all_image_ids(ann_file) -> List[int]:
    coco = json.loads(Path(ann_file).read_text())
    return sorted(i["id"] for i in coco["images"])


class CocoDetectionDataset(Dataset):
    """Reads a COCO-format JSON from scratch (no pycocotools).

    Each sample is a dict with:
      image    float32 (3, S, S), normalised
      boxes    float32 (N, 4) xyxy in letterboxed pixel coordinates
      labels   int64   (N,)   contiguous 0..C-1
      image_id int
      masks    uint8   (N, S, S)  only if ``use_masks=True``

    Augmentation randomness is derived from ``(seed, epoch, index)`` so runs are
    reproducible regardless of worker count. Call :meth:`set_epoch` each epoch
    (do not use ``persistent_workers``, or the new epoch will not reach workers).
    """

    def __init__(
        self,
        images_dir,
        ann_file,
        img_size: int = 320,
        train: bool = True,
        image_ids: Optional[Sequence[int]] = None,
        use_masks: bool = False,
        seed: int = 0,
    ):
        coco = json.loads(Path(ann_file).read_text())
        self.images_dir = Path(images_dir)
        self.img_size = img_size
        self.train = train
        self.use_masks = use_masks
        self.seed = seed
        self.epoch = 0

        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        self.class_names = [c["name"] for c in cats]

        self.anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            if not a.get("iscrowd", 0):
                self.anns_by_img[a["image_id"]].append(a)

        images = sorted(coco["images"], key=lambda i: i["id"])
        if image_ids is not None:
            wanted = set(image_ids)
            images = [i for i in images if i["id"] in wanted]
        self.images = images

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.images)

    def _load(self, idx: int):
        info = self.images[idx]
        bgr = cv2.imread(str(self.images_dir / info["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.images_dir / info["file_name"])
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"{info['file_name']}: file is {w}x{h} but COCO says {info['width']}x{info['height']}")

        boxes, labels, masks = [], [], []
        for a in self.anns_by_img.get(info["id"], []):
            x, y, bw, bh = a["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_to_idx[a["category_id"]])
            if self.use_masks:
                seg = a.get("segmentation")
                if isinstance(seg, list) and seg:
                    masks.append(polygons_to_mask(seg, h, w))
                else:  # no polygon: fall back to the box as a rectangular mask
                    rect = np.zeros((h, w), np.uint8)
                    rect[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = 1
                    masks.append(rect)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        labels = np.asarray(labels, np.int64)
        mask_arr = np.stack(masks) if masks else (np.zeros((0, h, w), np.uint8) if self.use_masks else None)
        return info, img, boxes, labels, mask_arr

    def __getitem__(self, idx: int):
        info, img, boxes, labels, masks = self._load(idx)
        h, w = img.shape[:2]
        rng = np.random.default_rng([self.seed, self.epoch, idx])

        m = letterbox_matrix(h, w, self.img_size)
        if self.train:
            m = random_affine_matrix(rng, self.img_size) @ m
            if rng.random() < 0.5:
                m = hflip_matrix(self.img_size) @ m

        img, boxes, labels, masks = transform_sample(img, boxes, labels, masks, m, self.img_size)
        if self.train:
            img = jitter_colour(img, rng)

        sample = {
            "image": torch.from_numpy(normalize(img)),
            "boxes": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "image_id": info["id"],
        }
        if masks is not None:
            sample["masks"] = torch.from_numpy(masks)
        return sample


def collate_fn(batch):
    """Stack images; keep variable-length targets as a list of dicts."""
    images = torch.stack([b["image"] for b in batch])
    targets = [{k: v for k, v in b.items() if k != "image"} for b in batch]
    return images, targets
