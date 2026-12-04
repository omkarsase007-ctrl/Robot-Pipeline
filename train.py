"""Phase 2: Custom PyTorch CNN Architecture, Manual Training Loop & Experiment Tracking.

This module implements:
1. `CustomMultiScaleDetector`: A custom-designed multi-branch Residual + Squeeze-and-Excitation
   CNN backbone with top-down Feature Pyramid Network (FPN) skip connections, an anchor-free
   center-grid detection head, and a foreground segmentation mask head (zero pre-built backbones).
2. `CustomDetectionSegmentationLoss`: Binary Focal objectness loss + CIoU & Smooth-L1 box
   regression + Label-Smoothed Cross-Entropy classification + BCE/Dice mask loss.
3. Manual PyTorch training & validation loop with gradient clipping, linear warmup + cosine
   annealing LR scheduler, early stopping, deterministic reproducibility, TensorBoard / W&B
   logging, epoch image visualization, and JSON metric export for Phase 3 RAG auditing.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import create_coco_dataloaders, denormalize_tensor_to_rgb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ConvBNAct(nn.Module):
    """Reusable Conv2d + BatchNorm2d + SiLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SqueezeExcite(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))
        return x * scale


class ResidualSEBlock(nn.Module):
    """Custom residual block with optional spatial downsampling, dilation, and SE attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            dilation=1,
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.se = SqueezeExcite(out_channels) if use_se else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.se(self.conv2(out))
        return self.act(out + identity)


class MultiBranchStem(nn.Module):
    """Multi-scale input stem combining 3x3 fine-edge and 5x5 contextual convolutions."""

    def __init__(self, in_channels: int = 3, out_channels: int = 48) -> None:
        super().__init__()
        half = out_channels // 2
        self.branch_3x3 = ConvBNAct(in_channels, half, kernel_size=3, stride=2, padding=1)
        self.branch_5x5 = ConvBNAct(in_channels, half, kernel_size=5, stride=2, padding=2)
        self.fuse = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b3 = self.branch_3x3(x)
        b5 = self.branch_5x5(x)
        return self.fuse(torch.cat([b3, b5], dim=1))


class CustomMultiScaleDetector(nn.Module):
    """Custom CNN object detector and foreground segmenter built from scratch.

    Architecture summary:
    - MultiBranchStem (stride 2): 3x3 + 5x5 parallel convolutions -> 48ch
    - Stage 1 (stride 4): 48ch -> 64ch (2x ResidualSEBlock)
    - Stage 2 (stride 8): 64ch -> 112ch (2x ResidualSEBlock, dilation=2 on second block)
    - Stage 3 (stride 16): 112ch -> 176ch (2x ResidualSEBlock)
    - Stage 4 (stride 32): 176ch -> 256ch (2x ResidualSEBlock)
    - Top-Down FPN Neck with 1x1 lateral skip connections fusing S4->S3->S2->S1
    - Detection Head at stride 8 (P3): objectness (1), class logits (C), normalized bbox (4)
    - Mask Head at stride 4 (P2): upsampled to full input resolution (1)
    """

    def __init__(self, num_classes: int, fpn_dim: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.det_stride = 8

        # Custom Backbone
        self.stem = MultiBranchStem(in_channels=3, out_channels=48)
        self.stage1 = nn.Sequential(
            ResidualSEBlock(48, 64, stride=2),
            ResidualSEBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            ResidualSEBlock(64, 112, stride=2),
            ResidualSEBlock(112, 112, stride=1, dilation=2),
        )
        self.stage3 = nn.Sequential(
            ResidualSEBlock(112, 176, stride=2),
            ResidualSEBlock(176, 176, stride=1),
        )
        self.stage4 = nn.Sequential(
            ResidualSEBlock(176, 256, stride=2),
            ResidualSEBlock(256, 256, stride=1),
        )

        # FPN Lateral 1x1 projections
        self.lat4 = nn.Conv2d(256, fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(176, fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(112, fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(64, fpn_dim // 2, kernel_size=1)

        # FPN Smooth 3x3 blocks
        self.smooth3 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3)
        self.smooth2 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3)
        self.smooth1 = ConvBNAct(fpn_dim + fpn_dim // 2, fpn_dim // 2, kernel_size=3)

        # Detection Head on P2 (stride 8)
        self.det_tower = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim, kernel_size=3),
            nn.Dropout2d(p=0.1),
            ConvBNAct(fpn_dim, fpn_dim, kernel_size=3),
        )
        self.obj_head = nn.Conv2d(fpn_dim, 1, kernel_size=1)
        self.cls_head = nn.Conv2d(fpn_dim, num_classes, kernel_size=1)
        self.box_head = nn.Conv2d(fpn_dim, 4, kernel_size=1)

        # Foreground Segmentation Head on P1 (stride 4 -> stride 1)
        self.mask_head = nn.Sequential(
            ConvBNAct(fpn_dim // 2, 48, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNAct(48, 32, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize objectness bias for sparse foreground prior (p = 0.05)
        prior_prob = 0.05
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.obj_head.bias, bias_init)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s0 = self.stem(x)       # stride 2
        s1 = self.stage1(s0)    # stride 4
        s2 = self.stage2(s1)    # stride 8
        s3 = self.stage3(s2)    # stride 16
        s4 = self.stage4(s3)    # stride 32

        p4 = self.lat4(s4)
        p3 = self.smooth3(
            self.lat3(s3) + F.interpolate(p4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(s2) + F.interpolate(p3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth1(
            torch.cat(
                [self.lat1(s1), F.interpolate(p2, size=s1.shape[-2:], mode="bilinear", align_corners=False)],
                dim=1,
            )
        )

        det_feat = self.det_tower(p2)
        obj_logits = self.obj_head(det_feat)  # (B, 1, Gh, Gw)
        cls_logits = self.cls_head(det_feat)  # (B, C, Gh, Gw)
        box_raw = self.box_head(det_feat)     # (B, 4, Gh, Gw)
        mask_logits = self.mask_head(p1)      # (B, 1, H, W)

        return {
            "obj_logits": obj_logits,
            "cls_logits": cls_logits,
            "box_raw": box_raw,
            "mask_logits": mask_logits,
        }


def decode_grid_boxes(
    box_raw: torch.Tensor,
    img_h: int,
    img_w: int,
) -> torch.Tensor:
    """Decode raw grid outputs (B, 4, Gh, Gw) into pixel [x1, y1, x2, y2] boxes (B, Gh, Gw, 4)."""
    bsz, _, gh, gw = box_raw.shape
    device = box_raw.device
    dtype = box_raw.dtype

    grid_y, grid_x = torch.meshgrid(
        torch.arange(gh, device=device, dtype=dtype),
        torch.arange(gw, device=device, dtype=dtype),
        indexing="ij",
    )  # (Gh, Gw)

    cell_w = float(img_w) / float(gw)
    cell_h = float(img_h) / float(gh)

    # Offset within grid cell in [0, 1], normalized width/height in [0, 1]
    sig = torch.sigmoid(box_raw)  # (B, 4, Gh, Gw)
    dx = sig[:, 0, :, :]
    dy = sig[:, 1, :, :]
    nw = sig[:, 2, :, :]
    nh = sig[:, 3, :, :]

    cx = (grid_x.unsqueeze(0) + dx) * cell_w
    cy = (grid_y.unsqueeze(0) + dy) * cell_h
    bw = nw * float(img_w)
    bh = nh * float(img_h)

    x1 = torch.clamp(cx - 0.5 * bw, 0.0, float(img_w))
    y1 = torch.clamp(cy - 0.5 * bh, 0.0, float(img_h))
    x2 = torch.clamp(cx + 0.5 * bw, 0.0, float(img_w))
    y2 = torch.clamp(cy + 0.5 * bh, 0.0, float(img_h))

    return torch.stack([x1, y1, x2, y2], dim=-1)  # (B, Gh, Gw, 4)


def compute_ciou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute Complete IoU (CIoU) loss between paired (N, 4) boxes."""
    eps = 1e-6
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    gx1, gy1, gx2, gy2 = target_xyxy.unbind(-1)

    pw = torch.clamp(px2 - px1, min=eps)
    ph = torch.clamp(py2 - py1, min=eps)
    gw = torch.clamp(gx2 - gx1, min=eps)
    gh = torch.clamp(gy2 - gy1, min=eps)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)

    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)
    union = pw * ph + gw * gh - inter + eps
    iou = inter / union

    # Center distance squared
    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)
    gcx = 0.5 * (gx1 + gx2)
    gcy = 0.5 * (gy1 + gy2)
    center_dist2 = (pcx - gcx) ** 2 + (pcy - gcy) ** 2

    # Enclosing diagonal squared
    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c2 = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2 + eps

    # Aspect ratio consistency
    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    ciou = iou - (center_dist2 / c2) - alpha * v
    return (1.0 - ciou).mean()


class CustomDetectionSegmentationLoss(nn.Module):
    """Multi-task custom loss: Focal Objectness + CIoU/L1 Box + Label-Smoothed CE + Dice/BCE Mask."""

    def __init__(
        self,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        obj_weight: float = 2.0,
        box_weight: float = 4.0,
        cls_weight: float = 1.5,
        mask_weight: float = 1.5,
    ) -> None:
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.obj_weight = obj_weight
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.mask_weight = mask_weight

    def _binary_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.focal_alpha + (1.0 - targets) * (1.0 - self.focal_alpha)
        focal = alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce
        return focal.sum() / torch.clamp(targets.sum(), min=1.0)

    def _dice_bce_mask_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
        dice = 1.0 - (2.0 * inter + 1e-6) / denom
        return 0.5 * bce + 0.5 * dice.mean()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, Any]],
        img_h: int,
        img_w: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        obj_logits = outputs["obj_logits"]    # (B, 1, Gh, Gw)
        cls_logits = outputs["cls_logits"]    # (B, C, Gh, Gw)
        box_raw = outputs["box_raw"]          # (B, 4, Gh, Gw)
        mask_logits = outputs["mask_logits"]  # (B, 1, H, W)

        bsz, _, gh, gw = obj_logits.shape
        device = obj_logits.device
        cell_w = float(img_w) / float(gw)
        cell_h = float(img_h) / float(gh)

        obj_targets = torch.zeros_like(obj_logits)
        pos_mask = torch.zeros((bsz, gh, gw), dtype=torch.bool, device=device)
        gt_boxes_grid = torch.zeros((bsz, gh, gw, 4), dtype=torch.float32, device=device)
        gt_labels_grid = torch.zeros((bsz, gh, gw), dtype=torch.long, device=device)
        fg_masks = torch.stack([t["fg_mask"].to(device) for t in targets], dim=0).unsqueeze(1)

        for b_idx, t in enumerate(targets):
            boxes = t["boxes"].to(device)
            labels = t["labels"].to(device)
            if len(boxes) == 0:
                continue

            # Assign each object center to its grid cell (smallest box wins collisions)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            order = torch.argsort(areas, descending=True)
            for idx in order:
                x1, y1, x2, y2 = boxes[idx]
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                gx = int(torch.clamp((cx / cell_w).floor(), 0, gw - 1).item())
                gy = int(torch.clamp((cy / cell_h).floor(), 0, gh - 1).item())
                obj_targets[b_idx, 0, gy, gx] = 1.0
                pos_mask[b_idx, gy, gx] = True
                gt_boxes_grid[b_idx, gy, gx] = boxes[idx]
                gt_labels_grid[b_idx, gy, gx] = labels[idx]

        loss_obj = self._binary_focal_loss(obj_logits, obj_targets)
        loss_mask = self._dice_bce_mask_loss(mask_logits, fg_masks)

        pred_boxes = decode_grid_boxes(box_raw, img_h, img_w)  # (B, Gh, Gw, 4)
        if pos_mask.any():
            p_boxes_pos = pred_boxes[pos_mask]
            g_boxes_pos = gt_boxes_grid[pos_mask]
            loss_ciou = compute_ciou_loss(p_boxes_pos, g_boxes_pos)

            # Normalized Smooth L1 stabilizes early epochs before overlap develops
            scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=torch.float32)
            loss_l1 = F.smooth_l1_loss(p_boxes_pos / scale, g_boxes_pos / scale)
            loss_box = loss_ciou + 2.0 * loss_l1

            cls_logits_hw = cls_logits.permute(0, 2, 3, 1)[pos_mask]  # (N_pos, C)
            gt_cls_pos = gt_labels_grid[pos_mask]
            loss_cls = F.cross_entropy(cls_logits_hw, gt_cls_pos, label_smoothing=0.05)
        else:
            loss_box = pred_boxes.sum() * 0.0
            loss_cls = cls_logits.sum() * 0.0

        total_loss = (
            self.obj_weight * loss_obj
            + self.box_weight * loss_box
            + self.cls_weight * loss_cls
            + self.mask_weight * loss_mask
        )

        breakdown = {
            "total": float(total_loss.detach().item()),
            "obj": float(loss_obj.detach().item()),
            "box": float(loss_box.detach().item()),
            "cls": float(loss_cls.detach().item()),
            "mask": float(loss_mask.detach().item()),
        }
        return total_loss, breakdown


@torch.no_grad()
def decode_predictions_nms(
    outputs: Dict[str, torch.Tensor],
    img_h: int,
    img_w: int,
    conf_thresh: float = 0.25,
    nms_iou_thresh: float = 0.5,
    max_det: int = 20,
) -> List[Dict[str, torch.Tensor]]:
    """Decode batched model outputs into per-image filtered boxes, scores, and labels."""
    obj_probs = torch.sigmoid(outputs["obj_logits"]).squeeze(1)   # (B, Gh, Gw)
    cls_probs = torch.softmax(outputs["cls_logits"], dim=1)       # (B, C, Gh, Gw)
    cls_scores, cls_labels = cls_probs.max(dim=1)                 # (B, Gh, Gw)
    boxes_grid = decode_grid_boxes(outputs["box_raw"], img_h, img_w)

    bsz = obj_probs.shape[0]
    results: List[Dict[str, torch.Tensor]] = []

    for b in range(bsz):
        scores_map = (obj_probs[b] * cls_scores[b]).reshape(-1)
        labels_map = cls_labels[b].reshape(-1)
        boxes_flat = boxes_grid[b].reshape(-1, 4)

        keep = scores_map >= conf_thresh
        if not keep.any():
            # Fallback: keep top-1 candidate if nothing passes threshold for visualization
            top_idx = torch.argmax(scores_map)
            results.append(
                {
                    "boxes": boxes_flat[top_idx : top_idx + 1].cpu(),
                    "scores": scores_map[top_idx : top_idx + 1].cpu(),
                    "labels": labels_map[top_idx : top_idx + 1].cpu(),
                }
            )
            continue

        b_boxes = boxes_flat[keep]
        b_scores = scores_map[keep]
        b_labels = labels_map[keep]

        # Greedy NMS on CPU
        order = torch.argsort(b_scores, descending=True)
        selected: List[int] = []
        boxes_np = b_boxes.cpu().numpy()
        for idx in order.tolist():
            box_i = boxes_np[idx]
            keep_box = True
            for s_idx in selected:
                box_s = boxes_np[s_idx]
                ix1 = max(box_i[0], box_s[0])
                iy1 = max(box_i[1], box_s[1])
                ix2 = min(box_i[2], box_s[2])
                iy2 = min(box_i[3], box_s[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_i = max(1e-6, (box_i[2] - box_i[0]) * (box_i[3] - box_i[1]))
                area_s = max(1e-6, (box_s[2] - box_s[0]) * (box_s[3] - box_s[1]))
                iou = inter / (area_i + area_s - inter + 1e-6)
                if iou >= nms_iou_thresh:
                    keep_box = False
                    break
            if keep_box:
                selected.append(idx)
            if len(selected) >= max_det:
                break

        sel_t = torch.tensor(selected, dtype=torch.long)
        results.append(
            {
                "boxes": b_boxes[sel_t].cpu(),
                "scores": b_scores[sel_t].cpu(),
                "labels": b_labels[sel_t].cpu(),
            }
        )
    return results


def compute_batch_detection_metrics(
    preds: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, Any]],
    pred_masks: torch.Tensor,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute precision@0.5, recall@0.5, mean best IoU, and foreground mask Dice."""
    tp = 0
    fp = 0
    fn = 0
    best_ious: List[float] = []
    dice_scores: List[float] = []

    mask_probs = torch.sigmoid(pred_masks).squeeze(1).cpu().numpy()

    for idx, (pred, tgt) in enumerate(zip(preds, targets)):
        p_boxes = pred["boxes"].numpy()
        g_boxes = tgt["boxes"].cpu().numpy()

        # Mask Dice
        pm = (mask_probs[idx] > 0.5).astype(np.float32)
        gm = tgt["fg_mask"].cpu().numpy().astype(np.float32)
        inter_m = float((pm * gm).sum())
        denom_m = float(pm.sum() + gm.sum())
        dice_scores.append((2.0 * inter_m + 1e-5) / (denom_m + 1e-5))

        if len(g_boxes) == 0 and len(p_boxes) == 0:
            continue
        if len(g_boxes) == 0:
            fp += len(p_boxes)
            continue
        if len(p_boxes) == 0:
            fn += len(g_boxes)
            best_ious.extend([0.0] * len(g_boxes))
            continue

        matched_gt: set[int] = set()
        for pb in p_boxes:
            best_iou = 0.0
            best_g = -1
            for gi, gb in enumerate(g_boxes):
                if gi in matched_gt:
                    continue
                ix1 = max(pb[0], gb[0])
                iy1 = max(pb[1], gb[1])
                ix2 = min(pb[2], gb[2])
                iy2 = min(pb[3], gb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                area_g = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                iou = inter / (area_p + area_g - inter + 1e-6)
                if iou > best_iou:
                    best_iou = iou
                    best_g = gi
            if best_iou >= iou_threshold and best_g >= 0:
                tp += 1
                matched_gt.add(best_g)
            else:
                fp += 1

        fn += len(g_boxes) - len(matched_gt)
        for gi, gb in enumerate(g_boxes):
            g_best = 0.0
            for pb in p_boxes:
                ix1 = max(pb[0], gb[0])
                iy1 = max(pb[1], gb[1])
                ix2 = min(pb[2], gb[2])
                iy2 = min(pb[3], gb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                area_g = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                g_best = max(g_best, inter / (area_p + area_g - inter + 1e-6))
            best_ious.append(g_best)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-6, precision + recall)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_iou": float(np.mean(best_ious)) if best_ious else 0.0,
        "mask_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
    }


def render_annotated_grid(
    images: torch.Tensor,
    targets: List[Dict[str, Any]],
    preds: List[Dict[str, torch.Tensor]],
    idx_to_name: Dict[int, str],
    max_images: int = 4,
) -> np.ndarray:
    """Render augmented images with GT (green) and predicted (orange) boxes for logging."""
    panels: List[np.ndarray] = []
    count = min(max_images, images.shape[0])

    for i in range(count):
        rgb = denormalize_tensor_to_rgb(images[i])
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Draw Ground Truth boxes in bright green
        gt_boxes = targets[i]["boxes"].cpu().numpy()
        gt_labels = targets[i]["labels"].cpu().numpy()
        for box, lbl in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 210, 60), 2)
            name = idx_to_name.get(int(lbl), str(lbl))
            cv2.putText(
                canvas,
                f"GT:{name[:8]}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (40, 210, 60),
                1,
                cv2.LINE_AA,
            )

        # Draw top Predicted boxes in orange
        p_boxes = preds[i]["boxes"].numpy()
        p_scores = preds[i]["scores"].numpy()
        p_labels = preds[i]["labels"].numpy()
        for box, score, lbl in zip(p_boxes[:8], p_scores[:8], p_labels[:8]):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 1)
            name = idx_to_name.get(int(lbl), str(lbl))
            cv2.putText(
                canvas,
                f"P:{name[:6]} {score:.2f}",
                (x1, min(canvas.shape[0] - 4, y2 + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )

        panels.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    while len(panels) < 2:
        panels.append(np.zeros_like(panels[0]))

    grid = np.concatenate(panels, axis=1)
    return grid


class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 6, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Update early stopping state and return True if this is a new best epoch."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


@dataclass
class TrainConfig:
    """Training hyperparameters and paths."""

    coco_json: str = "data/annotations/instances_pcb.json"
    image_dir: str = "data/raw_images"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    tensorboard_dir: str = "runs/pcb_detector"
    image_size: int = 320
    batch_size: int = 8
    epochs: int = 12
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    patience: int = 5
    val_ratio: float = 0.2
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "ai-vision-rag-pipeline"


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay learning-rate schedule."""

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, warmup_epochs))
        progress = float(epoch_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_and_evaluate(cfg: TrainConfig) -> Dict[str, Any]:
    """Run the manual PyTorch training & validation loop with experiment tracking."""
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training CustomMultiScaleDetector on device=%s", device)

    ckpt_dir = Path(cfg.checkpoint_dir)
    log_dir = Path(cfg.log_dir)
    vis_dir = log_dir / "epoch_visuals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_ds, val_ds = create_coco_dataloaders(
        coco_json_path=Path(cfg.coco_json),
        image_dir=Path(cfg.image_dir),
        image_size=(cfg.image_size, cfg.image_size),
        batch_size=cfg.batch_size,
        val_ratio=cfg.val_ratio,
        num_workers=0,
        seed=cfg.seed,
    )

    model = CustomMultiScaleDetector(num_classes=train_ds.num_classes, fpn_dim=128).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model parameters: total=%s, trainable=%s, classes=%d (%s)",
        f"{total_params:,}",
        f"{trainable_params:,}",
        train_ds.num_classes,
        list(train_ds.idx_to_cat_name.values()),
    )

    criterion = CustomDetectionSegmentationLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = build_lr_scheduler(optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs)
    early_stopper = EarlyStopping(patience=cfg.patience)

    writer = SummaryWriter(log_dir=cfg.tensorboard_dir)
    wandb_run = None
    if cfg.use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=cfg.wandb_project,
            config=asdict(cfg),
            mode=os.environ.get("WANDB_MODE", "offline"),
        )

    history: List[Dict[str, Any]] = []
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        train_totals: Dict[str, float] = {"total": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0, "mask": 0.0}
        n_train_batches = 0
        sample_train_vis: Optional[np.ndarray] = None

        for step, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            img_h, img_w = images.shape[-2:]

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, breakdown = criterion(outputs, targets, img_h=img_h, img_w=img_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in breakdown.items():
                train_totals[k] += v
            n_train_batches += 1

            if step == 0:
                preds_vis = decode_predictions_nms(outputs, img_h, img_w, conf_thresh=0.20)
                sample_train_vis = render_annotated_grid(
                    images.detach().cpu(),
                    targets,
                    preds_vis,
                    train_ds.idx_to_cat_name,
                    max_images=4,
                )

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_avgs = {k: v / max(1, n_train_batches) for k, v in train_totals.items()}

        # Validation pass
        model.eval()
        val_totals: Dict[str, float] = {"total": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0, "mask": 0.0}
        metric_accum: Dict[str, float] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": 0.0, "mask_dice": 0.0}
        n_val_batches = 0
        sample_val_vis: Optional[np.ndarray] = None

        with torch.no_grad():
            for v_step, (images, targets) in enumerate(val_loader):
                images = images.to(device)
                img_h, img_w = images.shape[-2:]
                outputs = model(images)
                _, breakdown = criterion(outputs, targets, img_h=img_h, img_w=img_w)

                for k, v in breakdown.items():
                    val_totals[k] += v

                preds = decode_predictions_nms(outputs, img_h, img_w, conf_thresh=0.22)
                batch_metrics = compute_batch_detection_metrics(
                    preds, targets, outputs["mask_logits"], iou_threshold=0.5
                )
                for mk, mv in batch_metrics.items():
                    metric_accum[mk] += mv
                n_val_batches += 1

                if v_step == 0:
                    sample_val_vis = render_annotated_grid(
                        images.cpu(),
                        targets,
                        preds,
                        val_ds.idx_to_cat_name,
                        max_images=4,
                    )

        val_avgs = {k: v / max(1, n_val_batches) for k, v in val_totals.items()}
        val_metrics = {k: v / max(1, n_val_batches) for k, v in metric_accum.items()}
        epoch_time = time.time() - t0

        # TensorBoard logging
        writer.add_scalar("lr", current_lr, epoch)
        for k, v in train_avgs.items():
            writer.add_scalar(f"train/loss_{k}", v, epoch)
        for k, v in val_avgs.items():
            writer.add_scalar(f"val/loss_{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        if sample_train_vis is not None:
            writer.add_image("samples/train_augmented", sample_train_vis, epoch, dataformats="HWC")
            vis_bgr = cv2.cvtColor(sample_train_vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(vis_dir / f"epoch_{epoch:02d}_train.png"), vis_bgr)
        if sample_val_vis is not None:
            writer.add_image("samples/val_predictions", sample_val_vis, epoch, dataformats="HWC")
            vis_bgr = cv2.cvtColor(sample_val_vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(vis_dir / f"epoch_{epoch:02d}_val.png"), vis_bgr)

        if wandb_run is not None:
            import wandb

            wb_payload: Dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                **{f"train/loss_{k}": v for k, v in train_avgs.items()},
                **{f"val/loss_{k}": v for k, v in val_avgs.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
            }
            if sample_train_vis is not None:
                wb_payload["samples/train_augmented"] = wandb.Image(sample_train_vis)
            if sample_val_vis is not None:
                wb_payload["samples/val_predictions"] = wandb.Image(sample_val_vis)
            wandb_run.log(wb_payload)

        is_best = early_stopper.step(val_avgs["total"])
        if is_best:
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_avgs["total"],
                    "val_metrics": val_metrics,
                    "categories": train_ds.idx_to_cat_name,
                    "config": asdict(cfg),
                },
                ckpt_dir / "best_model.pt",
            )

        epoch_record = {
            "epoch": epoch,
            "lr": round(current_lr, 6),
            "duration_sec": round(epoch_time, 2),
            "train_loss": {k: round(v, 4) for k, v in train_avgs.items()},
            "val_loss": {k: round(v, 4) for k, v in val_avgs.items()},
            "val_metrics": {k: round(v, 4) for k, v in val_metrics.items()},
            "is_best_checkpoint": is_best,
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | lr=%.5f | train_loss=%.4f | val_loss=%.4f | "
            "mIoU=%.3f | dice=%.3f | f1@0.5=%.3f | %.1fs%s",
            epoch,
            cfg.epochs,
            current_lr,
            train_avgs["total"],
            val_avgs["total"],
            val_metrics["mean_iou"],
            val_metrics["mask_dice"],
            val_metrics["f1"],
            epoch_time,
            " [BEST]" if is_best else "",
        )

        if early_stopper.should_stop:
            logger.info(
                "Early stopping triggered at epoch %d (best epoch=%d, best_val_loss=%.4f).",
                epoch,
                best_epoch,
                early_stopper.best_loss,
            )
            break

    writer.close()
    if wandb_run is not None:
        wandb_run.finish()

    summary = {
        "model_architecture": "CustomMultiScaleDetector (MultiBranchStem + ResidualSE + FPN)",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(device),
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "num_classes": train_ds.num_classes,
        "class_names": list(train_ds.idx_to_cat_name.values()),
        "best_epoch": best_epoch,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "early_stopped": early_stopper.should_stop,
        "epochs": history,
    }

    metrics_path = log_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved training metrics log to %s", metrics_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Train Custom CNN Detector & Segmenter on COCO Dataset"
    )
    parser.add_argument("--coco-json", type=str, default="data/annotations/instances_pcb.json")
    parser.add_argument("--image-dir", type=str, default="data/raw_images")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--tensorboard-dir", type=str, default="runs/pcb_detector")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        coco_json=args.coco_json,
        image_dir=args.image_dir,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        tensorboard_dir=args.tensorboard_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        use_wandb=args.use_wandb,
    )
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
