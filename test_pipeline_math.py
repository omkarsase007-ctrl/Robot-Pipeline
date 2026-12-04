"""Unit tests verifying geometric math, COCO validation, CNN gradients, and RAG tools."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from collect_and_annotate import validate_coco_dataset
from dataset import (
    COCOVisionDataset,
    TransformConfig,
    apply_affine_augmentation,
    apply_horizontal_flip,
    build_affine_matrix,
    letterbox_resize,
)
from llm_auditor import AuditToolkit
from train import CustomDetectionSegmentationLoss, CustomMultiScaleDetector


def test_letterbox_and_affine_sync_geometry() -> None:
    """Verify bounding boxes and binary masks stay aligned under letterbox + affine + flip."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (120, 100), (320, 260), (0, 255, 0), -1)

    mask = np.zeros((1, 480, 640), dtype=np.uint8)
    mask[0, 100:260, 120:320] = 1
    boxes = np.array([[120.0, 100.0, 320.0, 260.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)

    lb_img, lb_boxes, lb_masks, _ = letterbox_resize(img, boxes, mask, (320, 320))
    assert lb_img.shape == (320, 320, 3)
    assert lb_boxes.shape == (1, 4)
    # Check mask tight bbox matches letterbox bbox within 2 pixels
    ys, xs = np.where(lb_masks[0] > 0)
    assert abs(xs.min() - lb_boxes[0, 0]) <= 2.0
    assert abs(ys.min() - lb_boxes[0, 1]) <= 2.0

    # Horizontal flip
    fl_img, fl_boxes, fl_masks = apply_horizontal_flip(lb_img, lb_boxes, lb_masks)
    ys_f, xs_f = np.where(fl_masks[0] > 0)
    assert abs(xs_f.min() - fl_boxes[0, 0]) <= 2.0
    assert abs((xs_f.max() + 1) - fl_boxes[0, 2]) <= 2.0

    # Affine rotation + scale + translation
    m_aff = build_affine_matrix(320, 320, degrees=15.0, scale=0.9, translate_x=10.0, translate_y=-8.0, shear_x_deg=4.0, shear_y_deg=0.0)
    aff_img, aff_boxes, aff_masks, aff_labels = apply_affine_augmentation(
        fl_img, fl_boxes, fl_masks, labels, m_aff
    )
    assert aff_img.shape == (320, 320, 3)
    assert len(aff_boxes) == 1
    assert len(aff_labels) == 1
    ys_a, xs_a = np.where(aff_masks[0] > 0)
    assert aff_boxes[0, 0] == pytest.approx(float(xs_a.min()), abs=1.0)
    assert aff_boxes[0, 1] == pytest.approx(float(ys_a.min()), abs=1.0)
    assert aff_boxes[0, 2] == pytest.approx(float(xs_a.max() + 1), abs=1.0)
    assert aff_boxes[0, 3] == pytest.approx(float(ys_a.max() + 1), abs=1.0)


def test_custom_cnn_forward_backward_and_coco_dataset(tmp_path: Path) -> None:
    """Verify COCOVisionDataset, CustomMultiScaleDetector, loss, and backprop."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img = np.full((420, 500, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (50, 60), (200, 180), (255, 255, 255), -1)
    cv2.imwrite(str(img_dir / "sample_1.jpg"), img)

    coco = {
        "info": {"description": "test", "version": "1", "year": 2026, "contributor": "t", "date_created": "2026-01-01"},
        "licenses": [{"id": 1, "name": "CC", "url": "https://example.com"}],
        "categories": [
            {"id": 1, "name": "circuit board", "supercategory": "electronics"},
            {"id": 2, "name": "microchip", "supercategory": "electronics"},
        ],
        "images": [{"id": 1, "file_name": "sample_1.jpg", "width": 500, "height": 420}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 2,
                "bbox": [50.0, 60.0, 150.0, 120.0],
                "area": 18000.0,
                "iscrowd": 0,
                "segmentation": [[50.0, 60.0, 200.0, 60.0, 200.0, 180.0, 50.0, 180.0]],
            }
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    summary = validate_coco_dataset(coco_path, img_dir, min_images=1)
    assert summary["valid"] is True

    ds = COCOVisionDataset(coco_path, img_dir, TransformConfig(image_size=(256, 256), is_train=True))
    x, tgt = ds[0]
    assert x.shape == (3, 256, 256)

    model = CustomMultiScaleDetector(num_classes=2)
    criterion = CustomDetectionSegmentationLoss()
    outputs = model(x.unsqueeze(0))
    loss, breakdown = criterion(outputs, [tgt], 256, 256)
    loss.backward()

    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert set(breakdown.keys()) == {"total", "obj", "box", "cls", "mask"}

    # Check RAG AuditToolkit
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({"epochs": [], "best_epoch": 1}), encoding="utf-8")
    toolkit = AuditToolkit(coco_path, metrics_path)
    area_report = toolkit.compute_bbox_area_and_size_anomalies()
    assert area_report["total_annotations"] == 1
    assert area_report["bbox_area_px_stats"]["min"] == 18000.0
    imb_report = toolkit.analyze_class_imbalance()
    assert imb_report["per_class_breakdown"]["microchip"]["count"] == 1
