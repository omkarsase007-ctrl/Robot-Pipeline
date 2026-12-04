"""Phase 1.4 & Phase 2.1: OpenCV Geometric Preprocessing & Custom PyTorch COCO Dataset.

This module implements:
1. A mathematically exact OpenCV preprocessing and affine augmentation pipeline
   (letterbox resize, 2D homogeneous affine matrix transformations, horizontal flip,
   photometric jitter, and float32 normalization) that synchronously transforms images,
   bounding boxes, and binary segmentation masks.
2. A custom PyTorch `Dataset` (`COCOVisionDataset`) and `DataLoader` factory built from
   scratch directly on top of the COCO JSON format (no `torchvision.datasets`).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class TransformConfig:
    """Hyperparameters for OpenCV geometric and photometric transformations."""

    image_size: Tuple[int, int] = (320, 320)  # (height, width)
    is_train: bool = True
    affine_prob: float = 0.8
    hflip_prob: float = 0.5
    max_degrees: float = 15.0
    scale_range: Tuple[float, float] = (0.85, 1.15)
    translate_frac: float = 0.08
    shear_degrees: float = 6.0
    brightness_delta: float = 0.15
    contrast_range: Tuple[float, float] = (0.85, 1.15)
    min_box_pixels: float = 4.0
    min_visibility_ratio: float = 0.15
    pad_value: Tuple[int, int, int] = (114, 114, 114)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def rasterize_coco_polygons(
    segmentations: Sequence[Sequence[float]],
    height: int,
    width: int,
    fallback_bbox_xyxy: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Rasterize COCO polygon coordinates into a binary uint8 mask of shape (H, W)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    drew_any = False

    for poly in segmentations:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height - 1))
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], color=1)
        drew_any = True

    if (not drew_any or mask.sum() == 0) and fallback_bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in fallback_bbox_xyxy]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        mask[y1:y2, x1:x2] = 1

    return mask


def letterbox_resize(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    masks: np.ndarray,
    target_hw: Tuple[int, int],
    pad_value: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Aspect-ratio preserving resize + symmetric padding for image, boxes, and masks."""
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_hw

    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    resized_w = max(1, int(round(orig_w * scale)))
    resized_h = max(1, int(round(orig_h * scale)))

    if (resized_w, resized_h) != (orig_w, orig_h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_img = cv2.resize(image, (resized_w, resized_h), interpolation=interp)
    else:
        resized_img = image.copy()

    pad_w = target_w - resized_w
    pad_h = target_h - resized_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top

    padded_img = cv2.copyMakeBorder(
        resized_img,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )

    out_boxes = boxes_xyxy.copy().astype(np.float32)
    if len(out_boxes) > 0:
        out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * scale + pad_left
        out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * scale + pad_top
        out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]], 0.0, float(target_w))
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(target_h))

    if len(masks) > 0:
        out_masks = np.zeros((len(masks), target_h, target_w), dtype=np.uint8)
        for i in range(len(masks)):
            m_resized = cv2.resize(
                masks[i], (resized_w, resized_h), interpolation=cv2.INTER_NEAREST
            )
            out_masks[i, pad_top : pad_top + resized_h, pad_left : pad_left + resized_w] = (
                m_resized
            )
    else:
        out_masks = np.zeros((0, target_h, target_w), dtype=np.uint8)

    meta = {
        "scale": float(scale),
        "pad_left": float(pad_left),
        "pad_top": float(pad_top),
        "orig_w": float(orig_w),
        "orig_h": float(orig_h),
    }
    return padded_img, out_boxes, out_masks, meta


def build_affine_matrix(
    width: int,
    height: int,
    degrees: float,
    scale: float,
    translate_x: float,
    translate_y: float,
    shear_x_deg: float,
    shear_y_deg: float,
) -> np.ndarray:
    """Build a 2x3 OpenCV affine matrix centered at the image midpoint.

    Composition order: T_translate @ T_center_back @ T_shear @ T_rot_scale @ T_center_neg
    """
    cx = width * 0.5
    cy = height * 0.5

    # Move origin to image center
    t_center_neg = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_center_pos = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Rotation + isotropic scale
    rad = math.radians(degrees)
    cos_a = math.cos(rad) * scale
    sin_a = math.sin(rad) * scale
    t_rot_scale = np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    # Shear
    sx = math.tan(math.radians(shear_x_deg))
    sy = math.tan(math.radians(shear_y_deg))
    t_shear = np.array([[1.0, sx, 0.0], [sy, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Translation
    t_trans = np.array(
        [[1.0, 0.0, translate_x], [0.0, 1.0, translate_y], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    m_3x3 = t_trans @ t_center_pos @ t_shear @ t_rot_scale @ t_center_neg
    return m_3x3[:2, :]


def transform_boxes_affine(
    boxes_xyxy: np.ndarray,
    affine_2x3: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Transform [x1, y1, x2, y2] bounding boxes using a 2x3 affine matrix."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.copy()

    num_boxes = len(boxes_xyxy)
    # Construct 4 corners per box: shape (N, 4, 3)
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]

    corners = np.stack(
        [
            np.stack([x1, y1, np.ones(num_boxes)], axis=-1),
            np.stack([x2, y1, np.ones(num_boxes)], axis=-1),
            np.stack([x2, y2, np.ones(num_boxes)], axis=-1),
            np.stack([x1, y2, np.ones(num_boxes)], axis=-1),
        ],
        axis=1,
    )  # (N, 4, 3)

    transformed = corners @ affine_2x3.T  # (N, 4, 2)
    tx_min = np.clip(transformed[:, :, 0].min(axis=1), 0.0, float(width))
    ty_min = np.clip(transformed[:, :, 1].min(axis=1), 0.0, float(height))
    tx_max = np.clip(transformed[:, :, 0].max(axis=1), 0.0, float(width))
    ty_max = np.clip(transformed[:, :, 1].max(axis=1), 0.0, float(height))

    return np.stack([tx_min, ty_min, tx_max, ty_max], axis=1).astype(np.float32)


def apply_affine_augmentation(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    affine_2x3: np.ndarray,
    pad_value: Tuple[int, int, int] = (114, 114, 114),
    min_box_pixels: float = 4.0,
    min_visibility_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply an exact 2x3 affine matrix to image, masks, and boxes with tight mask fitting."""
    height, width = image.shape[:2]

    warped_img = cv2.warpAffine(
        image,
        affine_2x3,
        dsize=(width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_value,
    )

    if len(boxes_xyxy) == 0:
        return warped_img, boxes_xyxy, masks, labels

    orig_areas = np.maximum(
        (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]),
        1e-6,
    )
    corner_boxes = transform_boxes_affine(boxes_xyxy, affine_2x3, width, height)

    kept_boxes: List[np.ndarray] = []
    kept_masks: List[np.ndarray] = []
    kept_labels: List[int] = []

    has_masks = len(masks) == len(boxes_xyxy)
    for i in range(len(boxes_xyxy)):
        if has_masks:
            w_mask = cv2.warpAffine(
                masks[i],
                affine_2x3,
                dsize=(width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            ys, xs = np.where(w_mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                box = np.array(
                    [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    dtype=np.float32,
                )
            else:
                box = corner_boxes[i]
                w_mask = np.zeros((height, width), dtype=np.uint8)
        else:
            box = corner_boxes[i]
            w_mask = np.zeros((height, width), dtype=np.uint8)

        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        new_area = bw * bh
        visibility = new_area / float(orig_areas[i])

        if bw < min_box_pixels or bh < min_box_pixels:
            continue
        if visibility < min_visibility_ratio:
            continue
        if has_masks and int(w_mask.sum()) == 0:
            continue

        kept_boxes.append(box)
        kept_masks.append(w_mask)
        kept_labels.append(int(labels[i]))

    if not kept_boxes:
        return (
            warped_img,
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, height, width), dtype=np.uint8),
            np.zeros((0,), dtype=np.int64),
        )

    return (
        warped_img,
        np.stack(kept_boxes, axis=0).astype(np.float32),
        np.stack(kept_masks, axis=0).astype(np.uint8),
        np.array(kept_labels, dtype=np.int64),
    )


def apply_horizontal_flip(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    masks: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally flip image, [x1, y1, x2, y2] boxes, and (N, H, W) masks."""
    _, width = image.shape[:2]
    flipped_img = cv2.flip(image, 1)

    flipped_boxes = boxes_xyxy.copy()
    if len(flipped_boxes) > 0:
        old_x1 = boxes_xyxy[:, 0].copy()
        old_x2 = boxes_xyxy[:, 2].copy()
        flipped_boxes[:, 0] = float(width) - old_x2
        flipped_boxes[:, 2] = float(width) - old_x1

    flipped_masks = masks[:, :, ::-1].copy() if len(masks) > 0 else masks
    return flipped_img, flipped_boxes, flipped_masks


def apply_photometric_jitter(
    image_bgr: np.ndarray,
    brightness_delta: float,
    contrast_range: Tuple[float, float],
    rng: random.Random,
) -> np.ndarray:
    """Apply subtle brightness/contrast jitter in float32 space without altering geometry."""
    img_f = image_bgr.astype(np.float32)
    alpha = rng.uniform(contrast_range[0], contrast_range[1])
    beta = rng.uniform(-brightness_delta, brightness_delta) * 255.0
    jittered = np.clip(img_f * alpha + beta, 0.0, 255.0)
    return jittered.astype(np.uint8)


def normalize_image_to_tensor(
    image_bgr: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Convert uint8 BGR OpenCV image to normalized float32 CHW RGB PyTorch tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (rgb - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1)).copy()
    return torch.from_numpy(chw)


def denormalize_tensor_to_rgb(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Invert channel normalization back to uint8 RGB HWC numpy array for visualization."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((arr * std_arr + mean_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    return rgb


class OpenCVTransformPipeline:
    """Complete deterministic/stochastic OpenCV preprocessing pipeline for detection & masks."""

    def __init__(self, config: TransformConfig, seed: int = 42) -> None:
        self.config = config
        self.rng = random.Random(seed)

    def __call__(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        """Run resize -> optional horizontal flip -> optional affine -> photometric -> normalize."""
        img, boxes, msk, _ = letterbox_resize(
            image=image_bgr,
            boxes_xyxy=boxes_xyxy,
            masks=masks,
            target_hw=self.config.image_size,
            pad_value=self.config.pad_value,
        )
        lbl = labels.copy()

        if self.config.is_train:
            if self.rng.random() < self.config.hflip_prob:
                img, boxes, msk = apply_horizontal_flip(img, boxes, msk)

            if self.rng.random() < self.config.affine_prob:
                h, w = img.shape[:2]
                deg = self.rng.uniform(-self.config.max_degrees, self.config.max_degrees)
                sc = self.rng.uniform(self.config.scale_range[0], self.config.scale_range[1])
                tx = self.rng.uniform(-self.config.translate_frac, self.config.translate_frac) * w
                ty = self.rng.uniform(-self.config.translate_frac, self.config.translate_frac) * h
                shx = self.rng.uniform(-self.config.shear_degrees, self.config.shear_degrees)
                shy = self.rng.uniform(-self.config.shear_degrees, self.config.shear_degrees)

                m_aff = build_affine_matrix(w, h, deg, sc, tx, ty, shx, shy)
                img, boxes, msk, lbl = apply_affine_augmentation(
                    image=img,
                    boxes_xyxy=boxes,
                    masks=msk,
                    labels=lbl,
                    affine_2x3=m_aff,
                    pad_value=self.config.pad_value,
                    min_box_pixels=self.config.min_box_pixels,
                    min_visibility_ratio=self.config.min_visibility_ratio,
                )

            img = apply_photometric_jitter(
                img,
                brightness_delta=self.config.brightness_delta,
                contrast_range=self.config.contrast_range,
                rng=self.rng,
            )

        tensor_img = normalize_image_to_tensor(
            img, mean=self.config.mean, std=self.config.std
        )
        return tensor_img, boxes, msk, lbl


class COCOVisionDataset(Dataset):
    """Custom PyTorch Dataset reading COCO JSON directly with OpenCV preprocessing."""

    def __init__(
        self,
        coco_json_path: Path,
        image_dir: Path,
        transform_config: TransformConfig,
        image_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.coco_json_path = Path(coco_json_path)
        self.image_dir = Path(image_dir)
        self.transform = OpenCVTransformPipeline(transform_config, seed=seed)

        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        self.categories = sorted(coco["categories"], key=lambda c: int(c["id"]))
        # Map arbitrary COCO category_id -> contiguous 0-indexed class index
        self.cat_id_to_idx: Dict[int, int] = {
            int(c["id"]): idx for idx, c in enumerate(self.categories)
        }
        self.idx_to_cat_name: Dict[int, str] = {
            idx: str(c["name"]) for idx, c in enumerate(self.categories)
        }

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco["annotations"]:
            img_id = int(ann["image_id"])
            anns_by_img.setdefault(img_id, []).append(ann)

        allowed_ids = set(int(i) for i in image_ids) if image_ids is not None else None
        self.samples: List[Dict[str, Any]] = []
        for img_rec in coco["images"]:
            img_id = int(img_rec["id"])
            if allowed_ids is not None and img_id not in allowed_ids:
                continue
            self.samples.append(
                {
                    "id": img_id,
                    "file_name": str(img_rec["file_name"]),
                    "width": int(img_rec["width"]),
                    "height": int(img_rec["height"]),
                    "annotations": anns_by_img.get(img_id, []),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def num_classes(self) -> int:
        return len(self.categories)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        rec = self.samples[index]
        img_path = self.image_dir / rec["file_name"]
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image at {img_path}")

        orig_h, orig_w = image_bgr.shape[:2]
        anns = rec["annotations"]

        boxes_list: List[List[float]] = []
        labels_list: List[int] = []
        masks_list: List[np.ndarray] = []

        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(orig_w), x + w)
            y2 = min(float(orig_h), y + h)
            if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                continue

            cid = int(ann["category_id"])
            if cid not in self.cat_id_to_idx:
                continue

            mask = rasterize_coco_polygons(
                ann.get("segmentation", []),
                height=orig_h,
                width=orig_w,
                fallback_bbox_xyxy=[x1, y1, x2, y2],
            )
            boxes_list.append([x1, y1, x2, y2])
            labels_list.append(self.cat_id_to_idx[cid])
            masks_list.append(mask)

        if boxes_list:
            boxes_np = np.array(boxes_list, dtype=np.float32)
            labels_np = np.array(labels_list, dtype=np.int64)
            masks_np = np.stack(masks_list, axis=0).astype(np.uint8)
        else:
            boxes_np = np.zeros((0, 4), dtype=np.float32)
            labels_np = np.zeros((0,), dtype=np.int64)
            masks_np = np.zeros((0, orig_h, orig_w), dtype=np.uint8)

        img_tensor, aug_boxes, aug_masks, aug_labels = self.transform(
            image_bgr, boxes_np, masks_np, labels_np
        )

        _, target_h, target_w = img_tensor.shape
        if len(aug_masks) > 0:
            fg_mask = (aug_masks.max(axis=0) > 0).astype(np.float32)
        else:
            fg_mask = np.zeros((target_h, target_w), dtype=np.float32)

        target = {
            "boxes": torch.from_numpy(aug_boxes).float(),
            "labels": torch.from_numpy(aug_labels).long(),
            "masks": torch.from_numpy(aug_masks.astype(np.float32)),
            "fg_mask": torch.from_numpy(fg_mask).float(),
            "image_id": torch.tensor(rec["id"], dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            "file_name": rec["file_name"],
        }
        return img_tensor, target


def coco_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Collate variable-length object detection targets with stacked image tensors."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def split_coco_image_ids(
    coco_json_path: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministically split COCO image IDs into train and validation subsets."""
    with Path(coco_json_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)

    all_ids = [int(img["id"]) for img in coco["images"]]
    rng = random.Random(seed)
    rng.shuffle(all_ids)

    n_val = max(1, int(round(len(all_ids) * val_ratio)))
    val_ids = sorted(all_ids[:n_val])
    train_ids = sorted(all_ids[n_val:])
    return train_ids, val_ids


def create_coco_dataloaders(
    coco_json_path: Path,
    image_dir: Path,
    image_size: Tuple[int, int] = (320, 320),
    batch_size: int = 8,
    val_ratio: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, COCOVisionDataset, COCOVisionDataset]:
    """Create train and validation PyTorch DataLoaders from a COCO JSON dataset."""
    train_ids, val_ids = split_coco_image_ids(
        coco_json_path=coco_json_path, val_ratio=val_ratio, seed=seed
    )

    train_cfg = TransformConfig(image_size=image_size, is_train=True)
    val_cfg = TransformConfig(image_size=image_size, is_train=False)

    train_ds = COCOVisionDataset(
        coco_json_path=coco_json_path,
        image_dir=image_dir,
        transform_config=train_cfg,
        image_ids=train_ids,
        seed=seed,
    )
    val_ds = COCOVisionDataset(
        coco_json_path=coco_json_path,
        image_dir=image_dir,
        transform_config=val_cfg,
        image_ids=val_ids,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, train_ds, val_ds
