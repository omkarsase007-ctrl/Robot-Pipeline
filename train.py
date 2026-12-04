"""Phase 2: custom CNN detector + manual training loop.

Model: TinyDetNet, an anchor-free, single-scale detector (stride 16).
Each grid cell predicts: 1 objectness logit, 4 box distances (l, t, r, b from the
cell centre), and C class logits.

Usage
-----
    python train.py --images-dir data/images --ann-file data/annotations.json \
        --epochs 60 --tracker tensorboard
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms, box_iou

from dataset import CocoDetectionDataset, all_image_ids, collate_fn, draw_boxes, to_uint8

STRIDE = 16


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, d * (k - 1) // 2, dilation=d, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity (or 1x1-projected) skip connection."""

    def __init__(self, cin: int, cout: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, 1, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
        )
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class TinyDetNet(nn.Module):
    def __init__(self, num_classes: int, widths=(32, 64, 128, 256), depths=(1, 2, 2, 1)):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.stem = ConvBNAct(3, w0, 3, 2)  # /2
        self.stage1 = nn.Sequential(ResidualBlock(w0, w1, 2), *[ResidualBlock(w1, w1) for _ in range(depths[0] - 1)])  # /4
        self.stage2 = nn.Sequential(ResidualBlock(w1, w2, 2), *[ResidualBlock(w2, w2) for _ in range(depths[1] - 1)])  # /8
        self.stage3 = nn.Sequential(ResidualBlock(w2, w3, 2), *[ResidualBlock(w3, w3) for _ in range(depths[2] - 1)])  # /16
        # Dilated stage: bigger receptive field without losing spatial resolution.
        self.stage4 = nn.Sequential(*[ResidualBlock(w3, w3, dilation=2) for _ in range(depths[3])])
        self.head = nn.Sequential(ConvBNAct(w3, 128, 3), nn.Conv2d(128, 5 + num_classes, 1))
        self.num_classes = num_classes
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
        # Focal-loss prior: start with ~1% objectness so early loss isn't dominated by negatives.
        self.head[-1].bias.data[0] = -4.595

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        return self.head(x)  # (B, 5 + C, S, S)


# --------------------------------------------------------------------------- #
# Decoding, target assignment, loss
# --------------------------------------------------------------------------- #
def grid_centers(s: int, device, stride: int = STRIDE) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(s, device=device), torch.arange(s, device=device), indexing="ij")
    return torch.stack([(xs.reshape(-1) + 0.5) * stride, (ys.reshape(-1) + 0.5) * stride], -1).float()


def decode(output: torch.Tensor, stride: int = STRIDE):
    """-> obj_logits (B,P), cls_logits (B,P,C), boxes xyxy (B,P,4); P = S*S, row-major."""
    s = output.shape[-1]
    flat = output.flatten(2).transpose(1, 2)
    ltrb = F.softplus(flat[..., 1:5]) * stride
    centers = grid_centers(s, output.device, stride)
    boxes = torch.cat([centers - ltrb[..., :2], centers + ltrb[..., 2:]], dim=-1)
    return flat[..., 0], flat[..., 5:], boxes


@torch.no_grad()
def assign_targets(targets: List[Dict[str, torch.Tensor]], s: int, device, stride: int = STRIDE,
                   center_radius: float = 1.5):
    """A cell is positive for a GT box if its centre lies inside the box AND within
    ``center_radius * stride`` of the box centre. Every GT gets at least the cell
    containing its centre. If several GTs claim a cell, the smallest box wins.
    """
    p = s * s
    centers = grid_centers(s, device, stride)
    cx, cy = centers[:, 0:1], centers[:, 1:2]
    pos = torch.zeros(len(targets), p, dtype=torch.bool, device=device)
    gt_boxes = torch.zeros(len(targets), p, 4, device=device)
    gt_labels = torch.zeros(len(targets), p, dtype=torch.long, device=device)
    for b, t in enumerate(targets):
        boxes, labels = t["boxes"].to(device), t["labels"].to(device)
        n = len(boxes)
        if n == 0:
            continue
        x1, y1, x2, y2 = boxes.unbind(-1)
        bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = (cx > x1) & (cx < x2) & (cy > y1) & (cy < y2)
        near = ((cx - bcx).abs() < center_radius * stride) & ((cy - bcy).abs() < center_radius * stride)
        cand = inside & near  # (P, N)
        gi = (bcx / stride).long().clamp(0, s - 1)
        gj = (bcy / stride).long().clamp(0, s - 1)
        cand[gj * s + gi, torch.arange(n, device=device)] = True
        area = (x2 - x1) * (y2 - y1)
        cost = torch.where(cand, area.unsqueeze(0).expand(p, n), torch.full((p, n), float("inf"), device=device))
        best_area, best = cost.min(dim=1)
        pos[b] = torch.isfinite(best_area)
        gt_boxes[b] = boxes[best]
        gt_labels[b] = labels[best]
    return pos, gt_boxes, gt_labels


def sigmoid_focal_loss(logits, targets, alpha: float = 0.25, gamma: float = 2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * ce * (1 - p_t) ** gamma


def giou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Aligned (row-wise) 1 - GIoU for xyxy boxes."""
    ix1, iy1 = torch.max(pred[:, 0], target[:, 0]), torch.max(pred[:, 1], target[:, 1])
    ix2, iy2 = torch.min(pred[:, 2], target[:, 2]), torch.min(pred[:, 3], target[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = area_p + area_t - inter + eps
    iou = inter / union
    ex1, ey1 = torch.min(pred[:, 0], target[:, 0]), torch.min(pred[:, 1], target[:, 1])
    ex2, ey2 = torch.max(pred[:, 2], target[:, 2]), torch.max(pred[:, 3], target[:, 3])
    enclose = (ex2 - ex1) * (ey2 - ey1) + eps
    return 1.0 - (iou - (enclose - union) / enclose)


class DetectionLoss(nn.Module):
    """focal(objectness) + cross-entropy(class) + GIoU(box), normalised by #positives."""

    def __init__(self, w_obj: float = 1.0, w_cls: float = 1.0, w_box: float = 2.0):
        super().__init__()
        self.w = (w_obj, w_cls, w_box)

    def forward(self, output: torch.Tensor, targets):
        obj_logits, cls_logits, boxes = decode(output)
        pos, gt_boxes, gt_labels = assign_targets(targets, output.shape[-1], output.device)
        num_pos = pos.sum().clamp(min=1).float()
        l_obj = sigmoid_focal_loss(obj_logits, pos.float()).sum() / num_pos
        if pos.any():
            l_cls = F.cross_entropy(cls_logits[pos], gt_labels[pos])
            l_box = giou_loss(boxes[pos], gt_boxes[pos]).mean()
        else:  # keep the graph alive when a batch has no objects
            l_cls = l_box = output.sum() * 0.0
        total = self.w[0] * l_obj + self.w[1] * l_cls + self.w[2] * l_box
        return total, {"obj": l_obj.detach(), "cls": l_cls.detach(), "box": l_box.detach()}


# --------------------------------------------------------------------------- #
# Inference + metric
# --------------------------------------------------------------------------- #
@torch.no_grad()
def postprocess(output: torch.Tensor, score_thr: float = 0.05, nms_iou: float = 0.5, max_det: int = 100):
    obj_logits, cls_logits, boxes = decode(output)
    scores_all = obj_logits.sigmoid().unsqueeze(-1) * cls_logits.softmax(-1)  # (B, P, C)
    results = []
    for b in range(output.shape[0]):
        p_idx, c_idx = (scores_all[b] > score_thr).nonzero(as_tuple=True)
        s, bx = scores_all[b][p_idx, c_idx], boxes[b][p_idx]
        keep = batched_nms(bx, s, c_idx, nms_iou)[:max_det]
        results.append({"boxes": bx[keep].cpu(), "scores": s[keep].cpu(), "labels": c_idx[keep].cpu()})
    return results


def mean_ap(preds, gts, num_classes: int, iou_thr: float = 0.5) -> float:
    """VOC-style all-point AP@iou_thr averaged over classes that have ground truth."""
    aps = []
    for c in range(num_classes):
        n_gt = sum(int((g["labels"] == c).sum()) for g in gts)
        if n_gt == 0:
            continue
        dets = []
        for i, p in enumerate(preds):
            m = p["labels"] == c
            dets += [(s, i, b) for s, b in zip(p["scores"][m].tolist(), p["boxes"][m])]
        dets.sort(key=lambda d: -d[0])
        gt_c = {i: g["boxes"][g["labels"] == c].cpu() for i, g in enumerate(gts)}
        used = {i: torch.zeros(len(b), dtype=torch.bool) for i, b in gt_c.items()}
        tp, fp = np.zeros(len(dets)), np.zeros(len(dets))
        for k, (_, i, b) in enumerate(dets):
            if len(gt_c[i]) == 0:
                fp[k] = 1
                continue
            ious = box_iou(b.unsqueeze(0), gt_c[i])[0]
            j = int(ious.argmax())
            if ious[j] >= iou_thr and not used[i][j]:
                tp[k], used[i][j] = 1, True
            else:
                fp[k] = 1
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
        mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return float(np.mean(aps)) if aps else 0.0


# --------------------------------------------------------------------------- #
# Utilities: seeding, early stopping, tracking
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def split_ids(ids: List[int], val_frac: float, seed: int):
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_frac)))
    val = sorted(ids[i] for i in perm[:n_val])
    train = sorted(ids[i] for i in perm[n_val:])
    return train, val


class EarlyStopping:
    """Stop when the monitored value (lower is better) hasn't improved for ``patience`` epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter = float("inf"), 0

    def step(self, value: float) -> bool:
        """Record a value; return True if it was a new best."""
        if value < self.best - self.min_delta:
            self.best, self.counter = value, 0
            return True
        self.counter += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience


class Tracker:
    """Thin wrapper so the loop doesn't care whether W&B, TensorBoard or nothing is used."""

    def __init__(self, kind: str, out_dir: Path, config: dict):
        self.kind, self.writer, self.wandb = kind, None, None
        if kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(out_dir / "tb"))
        elif kind == "wandb":
            import wandb
            wandb.init(project="robot-arm-detector", config=config, dir=str(out_dir))
            self.wandb = wandb

    def log_scalars(self, values: Dict[str, float], step: int) -> None:
        if self.writer:
            for k, v in values.items():
                self.writer.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log(values, step=step)

    def log_images(self, tag: str, images: List[np.ndarray], step: int) -> None:
        if self.writer:
            for i, img in enumerate(images):
                self.writer.add_image(f"{tag}/{i}", img, step, dataformats="HWC")
        if self.wandb:
            self.wandb.log({tag: [self.wandb.Image(im) for im in images]}, step=step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        if self.wandb:
            self.wandb.finish()


def log_augmented_samples(tracker: Tracker, dataset: CocoDetectionDataset, epoch: int, n: int = 8) -> None:
    dataset.set_epoch(epoch)
    imgs = []
    for i in range(min(n, len(dataset))):
        s = dataset[i]
        imgs.append(draw_boxes(to_uint8(s["image"]), s["boxes"].numpy(), s["labels"].numpy(), dataset.class_names))
    tracker.log_images("train/augmented_samples", imgs, epoch)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None,
              grad_clip: float = 1.0, num_classes: int = 1):
    training = optimizer is not None
    model.train(training)
    sums: Dict[str, torch.Tensor] = {}
    seen = 0
    preds, gts = [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
            output = model(images)
            loss, parts = criterion(output, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()  # OneCycleLR steps per batch
            bs = images.shape[0]
            seen += bs
            for k, v in {"loss": loss.detach(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v * bs
            if not training:
                preds += postprocess(output.detach())
                gts += [{"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in targets]
    stats = {k: float(v) / max(seen, 1) for k, v in sums.items()}
    if not training:
        stats["map50"] = mean_ap(preds, gts, num_classes)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, default=Path("data/images"))
    ap.add_argument("--ann-file", type=Path, default=Path("data/annotations.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--tracker", choices=["tensorboard", "wandb", "none"], default="tensorboard")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({**vars(args), "device": str(device)},
                                                          indent=2, default=str))

    train_ids, val_ids = split_ids(all_image_ids(args.ann_file), args.val_frac, args.seed)
    kw = dict(images_dir=args.images_dir, ann_file=args.ann_file, img_size=args.img_size, seed=args.seed)
    train_ds = CocoDetectionDataset(train=True, image_ids=train_ids, **kw)
    val_ds = CocoDetectionDataset(train=False, image_ids=val_ids, **kw)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                              collate_fn=collate_fn, generator=gen, drop_last=len(train_ds) > args.batch_size,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers,
                            collate_fn=collate_fn, pin_memory=device.type == "cuda")
    print(f"train={len(train_ds)} val={len(val_ds)} classes={train_ds.class_names} device={device}")

    model = TinyDetNet(train_ds.num_classes).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = DetectionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.2)
    stopper = EarlyStopping(args.patience)
    tracker = Tracker(args.tracker, args.out_dir, vars(args))
    metrics_path = args.out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scheduler,
                       num_classes=train_ds.num_classes)
        va = run_epoch(model, val_loader, criterion, device, num_classes=val_ds.num_classes)
        lr = optimizer.param_groups[0]["lr"]
        improved = stopper.step(va["loss"])
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "classes": train_ds.class_names,
                        "img_size": args.img_size}, args.out_dir / "best.pt")

        row = {"epoch": epoch, "lr": lr, "train_loss": tr["loss"], "val_loss": va["loss"],
               "train_obj": tr["obj"], "train_cls": tr["cls"], "train_box": tr["box"],
               "val_obj": va["obj"], "val_cls": va["cls"], "val_box": va["box"],
               "val_map50": va["map50"], "best": improved, "seconds": round(time.time() - t0, 2)}
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        tracker.log_scalars({"loss/train": tr["loss"], "loss/val": va["loss"], "val/map50": va["map50"],
                             "lr": lr, "loss/val_box": va["box"], "loss/val_obj": va["obj"]}, epoch)
        log_augmented_samples(tracker, train_ds, epoch)
        print(f"epoch {epoch:03d} | train {tr['loss']:.4f} | val {va['loss']:.4f} | "
              f"mAP@0.5 {va['map50']:.3f} | lr {lr:.2e}{' *' if improved else ''}")
        if stopper.should_stop:
            print(f"early stopping at epoch {epoch} (best val loss {stopper.best:.4f})")
            break
    tracker.close()


if __name__ == "__main__":
    main()
