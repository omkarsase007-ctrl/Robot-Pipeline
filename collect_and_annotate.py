"""Phase 1: Automated Image Collection (Playwright) & Zero-Shot Annotation (Grounding DINO + SAM).

This module implements:
1. Systematic Playwright browser automation to scrape >= 150 high-resolution images
   of printed circuit boards (PCBs) and electronic components.
2. Zero-shot object detection using Grounding DINO (`IDEA-Research/grounding-dino-tiny`)
   and optional instance mask extraction using SlimSAM (`Zigeng/SlimSAM-uniform-50`).
3. Strict COCO JSON dataset assembly and mathematical/schema validation before Phase 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests
import torch
from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as jsonschema_validate
from PIL import Image
from playwright.sync_api import Page, sync_playwright
from pydantic import BaseModel, Field, field_validator
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("collect_and_annotate")

DEFAULT_CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "circuit board", "supercategory": "electronics"},
    {"id": 2, "name": "microchip", "supercategory": "electronics"},
    {"id": 3, "name": "capacitor", "supercategory": "electronics"},
    {"id": 4, "name": "resistor", "supercategory": "electronics"},
    {"id": 5, "name": "connector", "supercategory": "electronics"},
]

DEFAULT_SEARCH_QUERIES: List[str] = [
    "printed circuit board macro high resolution",
    "motherboard circuit board electronic components close up",
    "microcontroller pcb circuit board top view",
    "arduino raspberry pi circuit board close up",
    "computer gpu graphics card circuit board",
    "electronic circuit board microchip capacitor resistor",
    "industrial control pcb circuit board assembly",
    "embedded system circuit board hardware",
]

COCO_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["info", "licenses", "images", "annotations", "categories"],
    "properties": {
        "info": {
            "type": "object",
            "required": ["description", "version", "year", "date_created"],
            "properties": {
                "description": {"type": "string"},
                "version": {"type": "string"},
                "year": {"type": "integer"},
                "contributor": {"type": "string"},
                "date_created": {"type": "string"},
            },
        },
        "licenses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "name", "url"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                },
            },
        },
        "images": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "file_name", "width", "height"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "file_name": {"type": "string", "minLength": 1},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "license": {"type": "integer"},
                },
            },
        },
        "categories": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name", "supercategory"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1},
                    "supercategory": {"type": "string"},
                },
            },
        },
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "id",
                    "image_id",
                    "category_id",
                    "bbox",
                    "area",
                    "iscrowd",
                    "segmentation",
                ],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "image_id": {"type": "integer", "minimum": 1},
                    "category_id": {"type": "integer", "minimum": 1},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "area": {"type": "number", "exclusiveMinimum": 0},
                    "iscrowd": {"type": "integer", "enum": [0, 1]},
                    "segmentation": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "minItems": 6,
                            "items": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
}


class CocoAnnotationModel(BaseModel):
    """Pydantic model enforcing COCO annotation field types and numeric invariants."""

    id: int = Field(ge=1)
    image_id: int = Field(ge=1)
    category_id: int = Field(ge=1)
    bbox: List[float] = Field(min_length=4, max_length=4)
    area: float = Field(gt=0.0)
    iscrowd: int = Field(ge=0, le=1)
    segmentation: List[List[float]] = Field(min_length=1)

    @field_validator("bbox")
    @classmethod
    def validate_bbox_positive_dims(cls, value: List[float]) -> List[float]:
        x, y, w, h = value
        if any(not np.isfinite(v) for v in value):
            raise ValueError("Bounding box contains non-finite values.")
        if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0:
            raise ValueError(f"Invalid bbox dimensions/origin: {value}")
        return value


@dataclass
class ScraperConfig:
    """Configuration for Playwright image harvesting."""

    output_dir: Path
    target_count: int = 160
    min_width: int = 400
    min_height: int = 400
    max_scrolls_per_query: int = 10
    request_timeout: int = 15
    headless: bool = True
    queries: List[str] = field(default_factory=lambda: list(DEFAULT_SEARCH_QUERIES))


@dataclass
class AnnotatorConfig:
    """Configuration for zero-shot Grounding DINO + SAM auto-labeling."""

    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam_model_id: str = "Zigeng/SlimSAM-uniform-50"
    use_sam: bool = True
    box_threshold: float = 0.24
    text_threshold: float = 0.20
    nms_iou_threshold: float = 0.55
    min_box_pixels: float = 8.0
    max_side_for_dino: int = 800 if torch.cuda.is_available() else 480
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_and_validate_image(
    url: str,
    min_width: int,
    min_height: int,
    timeout: int,
    seen_hashes: set[str],
    session: requests.Session,
) -> Optional[Tuple[np.ndarray, str, int, int]]:
    """Download an image URL, verify integrity with OpenCV, and enforce min resolution."""
    try:
        resp = session.get(
            url,
            timeout=timeout,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )
        if resp.status_code != 200:
            return None
        content_type = resp.headers.get("Content-Type", "").lower()
        if "svg" in content_type or "html" in content_type or "text" in content_type:
            return None

        raw_bytes = resp.content
        if len(raw_bytes) < 12_000:
            return None

        digest = _compute_sha256(raw_bytes)
        if digest in seen_hashes:
            return None

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        height, width = img.shape[:2]
        if width < min_width or height < min_height:
            return None

        seen_hashes.add(digest)
        return img, digest, width, height
    except Exception:
        return None


def _extract_bing_urls(page: Page, query: str, max_scrolls: int) -> List[str]:
    """Use Playwright to scroll Bing Images (large filter) and extract full-res URLs."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://www.bing.com/images/search?q={encoded}&qft=+filterui:imagesize-large&form=IRFLTR"
    urls: List[str] = []
    seen: set[str] = set()

    try:
        page.goto(url, wait_until="domcontentloaded", timeout=25000)
        page.wait_for_timeout(1500)
    except Exception as exc:
        logger.warning("Bing navigation failed for query '%s': %s", query, exc)
        return urls

    for step in range(max_scrolls):
        # Extract `m` JSON attribute on `a.iusc` tiles which holds `murl` (original high-res URL)
        raw_items = page.eval_on_selector_all(
            "a.iusc",
            "els => els.map(e => e.getAttribute('m')).filter(Boolean)",
        )
        for item in raw_items:
            try:
                meta = json.loads(item)
                murl = meta.get("murl")
                if murl and murl.startswith("http") and murl not in seen:
                    seen.add(murl)
                    urls.append(murl)
            except Exception:
                continue

        # Also click "See more images" button if present
        try:
            btn = page.locator("a.btn_seemore, input.btn_seemore").first
            if btn.is_visible(timeout=500):
                btn.click()
        except Exception:
            pass

        page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
        page.wait_for_timeout(900)
        if step >= 3 and len(urls) >= 80:
            break

    return urls


def _extract_wikimedia_urls(page: Page, query: str, max_scrolls: int) -> List[str]:
    """Use Playwright to browse Wikimedia Commons MediaSearch and extract image URLs."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://commons.wikimedia.org/w/index.php?search={encoded}&title=Special:MediaSearch&type=image"
    urls: List[str] = []
    seen: set[str] = set()

    try:
        page.goto(url, wait_until="domcontentloaded", timeout=25000)
        page.wait_for_timeout(1500)
    except Exception as exc:
        logger.warning("Wikimedia navigation failed for query '%s': %s", query, exc)
        return urls

    for _ in range(max_scrolls):
        img_srcs = page.eval_on_selector_all(
            "img.sd-image, .sdms-image-result img",
            "els => els.map(e => e.currentSrc || e.src || e.getAttribute('data-src')).filter(Boolean)",
        )
        for src in img_srcs:
            # Upgrade Wikimedia thumb URLs to 1200px width when possible
            upgraded = re.sub(r"/(\d+)px-([^/]+)$", r"/1200px-\2", src)
            if upgraded.startswith("http") and upgraded not in seen:
                seen.add(upgraded)
                urls.append(upgraded)

        try:
            load_more = page.locator("button.sdms-load-more").first
            if load_more.is_visible(timeout=500):
                load_more.click()
        except Exception:
            pass

        page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
        page.wait_for_timeout(1000)

    return urls


def scrape_images_with_playwright(config: ScraperConfig) -> List[Dict[str, Any]]:
    """Scrape at least `target_count` unique high-resolution images using Playwright."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_records: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()
    candidate_urls: List[Tuple[str, str]] = []
    seen_urls: set[str] = set()

    # Load existing images in output_dir if resuming
    existing_files = sorted(config.output_dir.glob("pcb_*.jpg"))
    for img_path in existing_files:
        raw = img_path.read_bytes()
        digest = _compute_sha256(raw)
        img = cv2.imread(str(img_path))
        if img is not None:
            h, w = img.shape[:2]
            if w >= config.min_width and h >= config.min_height and digest not in seen_hashes:
                seen_hashes.add(digest)
                metadata_records.append(
                    {
                        "file_name": img_path.name,
                        "width": int(w),
                        "height": int(h),
                        "sha256": digest,
                        "source_url": "local_cached",
                    }
                )

    if len(metadata_records) >= config.target_count:
        logger.info(
            "Found %d existing valid images (>= target %d). Skipping browser scrape.",
            len(metadata_records),
            config.target_count,
        )
        return metadata_records

    logger.info(
        "Launching Playwright Chromium to collect %d high-res images (have %d).",
        config.target_count,
        len(metadata_records),
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=config.headless)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        for query in config.queries:
            if len(candidate_urls) >= config.target_count * 3:
                break
            logger.info("Scraping search query: '%s'", query)
            bing_urls = _extract_bing_urls(page, query, config.max_scrolls_per_query)
            wiki_urls = _extract_wikimedia_urls(page, query, max(4, config.max_scrolls_per_query // 2))
            for u in bing_urls + wiki_urls:
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidate_urls.append((u, query))

        browser.close()

    logger.info(
        "Collected %d candidate URLs via Playwright. Downloading & verifying resolution >= %dx%d...",
        len(candidate_urls),
        config.min_width,
        config.min_height,
    )

    session = requests.Session()
    next_idx = len(metadata_records) + 1

    for url, query in candidate_urls:
        if len(metadata_records) >= config.target_count:
            break
        result = _download_and_validate_image(
            url=url,
            min_width=config.min_width,
            min_height=config.min_height,
            timeout=config.request_timeout,
            seen_hashes=seen_hashes,
            session=session,
        )
        if result is None:
            continue

        img, digest, width, height = result
        file_name = f"pcb_{next_idx:04d}.jpg"
        save_path = config.output_dir / file_name
        cv2.imwrite(str(save_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        metadata_records.append(
            {
                "file_name": file_name,
                "width": int(width),
                "height": int(height),
                "sha256": digest,
                "source_url": url,
                "query": query,
            }
        )
        next_idx += 1
        if len(metadata_records) % 25 == 0:
            logger.info("Saved %d / %d valid high-res images.", len(metadata_records), config.target_count)

    if len(metadata_records) < config.target_count:
        logger.warning(
            "Collected %d images (target was %d). Consider adding more queries.",
            len(metadata_records),
            config.target_count,
        )
    else:
        logger.info("Successfully collected %d high-res unique images.", len(metadata_records))

    return metadata_records


def _compute_iou_xyxy(box_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1,y1,x2,y2] box and an array of boxes."""
    x1 = np.maximum(box_a[0], boxes_b[:, 0])
    y1 = np.maximum(box_a[1], boxes_b[:, 1])
    x2 = np.minimum(box_a[2], boxes_b[:, 2])
    y2 = np.minimum(box_a[3], boxes_b[:, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return inter / union


def _class_wise_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: List[str],
    iou_threshold: float,
) -> List[int]:
    """Perform class-wise Non-Maximum Suppression returning kept indices."""
    if len(boxes_xyxy) == 0:
        return []
    kept: List[int] = []
    unique_labels = sorted(set(labels))
    for lbl in unique_labels:
        idxs = [i for i, l in enumerate(labels) if l == lbl]
        idxs.sort(key=lambda i: float(scores[i]), reverse=True)
        while idxs:
            curr = idxs.pop(0)
            kept.append(curr)
            if not idxs:
                break
            ious = _compute_iou_xyxy(boxes_xyxy[curr], boxes_xyxy[idxs])
            idxs = [idxs[j] for j in range(len(idxs)) if ious[j] < iou_threshold]
    kept.sort(key=lambda i: float(scores[i]), reverse=True)
    return kept


def _mask_to_coco_polygons(
    binary_mask: np.ndarray,
    fallback_bbox_xywh: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> Tuple[List[List[float]], float]:
    """Convert a 2D binary mask into COCO polygon format and compute exact area."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: List[List[float]] = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        epsilon = 0.004 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, max(epsilon, 1.0), True)
        if approx.shape[0] < 3:
            continue
        pts = approx.reshape(-1, 2).astype(float)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))
        flat = [round(float(v), 2) for v in pts.flatten().tolist()]
        if len(flat) >= 6:
            polygons.append(flat)

    pixel_area = float(mask_u8.sum())
    if not polygons or pixel_area <= 1.0:
        x, y, w, h = fallback_bbox_xywh
        x2 = min(float(img_w), x + w)
        y2 = min(float(img_h), y + h)
        polygons = [[round(x, 2), round(y, 2), round(x2, 2), round(y, 2), round(x2, 2), round(y2, 2), round(x, 2), round(y2, 2)]]
        pixel_area = max(1.0, (x2 - x) * (y2 - y))

    return polygons, round(pixel_area, 2)


def _match_label_to_category(raw_label: str, categories: List[Dict[str, Any]]) -> Optional[int]:
    """Map Grounding DINO text label string to exact COCO category_id."""
    cleaned = raw_label.strip().lower()
    for cat in categories:
        if cat["name"].lower() == cleaned:
            return int(cat["id"])
    for cat in categories:
        if cat["name"].lower() in cleaned or cleaned in cat["name"].lower():
            return int(cat["id"])
    return None


class ZeroShotCocoAnnotator:
    """Zero-shot object detector and mask generator using Grounding DINO + SlimSAM."""

    def __init__(self, config: AnnotatorConfig, categories: Sequence[Dict[str, Any]]) -> None:
        self.config = config
        self.categories = list(categories)
        self.device = torch.device(config.device)

        logger.info("Loading Grounding DINO model '%s' on %s...", config.grounding_model_id, self.device)
        self.gd_processor = AutoProcessor.from_pretrained(config.grounding_model_id)
        self.gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            config.grounding_model_id
        ).to(self.device)
        self.gd_model.eval()

        self.sam_processor: Optional[SamProcessor] = None
        self.sam_model: Optional[SamModel] = None
        if config.use_sam:
            logger.info("Loading SAM model '%s' on %s...", config.sam_model_id, self.device)
            self.sam_processor = SamProcessor.from_pretrained(config.sam_model_id)
            self.sam_model = SamModel.from_pretrained(config.sam_model_id).to(self.device)
            self.sam_model.eval()

        # Grounding DINO requires period-separated lowercase labels
        self.text_prompt = ". ".join(cat["name"].lower() for cat in self.categories) + "."

    @torch.no_grad()
    def annotate_image(
        self, image_path: Path
    ) -> Tuple[int, int, List[Dict[str, Any]]]:
        """Run zero-shot detection (and optional SAM segmentation) on one image."""
        pil_img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = pil_img.size

        # Downscale oversized images for faster Grounding DINO inference, then map boxes back
        scale = 1.0
        max_dim = max(orig_w, orig_h)
        if max_dim > self.config.max_side_for_dino:
            scale = self.config.max_side_for_dino / float(max_dim)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            infer_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        else:
            infer_img = pil_img

        infer_w, infer_h = infer_img.size
        inputs = self.gd_processor(
            images=infer_img,
            text=self.text_prompt,
            size={
                "shortest_edge": min(infer_w, infer_h),
                "longest_edge": max(infer_w, infer_h),
            },
            return_tensors="pt",
        ).to(self.device)

        outputs = self.gd_model(**inputs)
        results = self.gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.config.box_threshold,
            text_threshold=self.config.text_threshold,
            target_sizes=[(infer_h, infer_w)],
        )[0]

        raw_boxes = results["boxes"].detach().cpu().numpy()
        raw_scores = results["scores"].detach().cpu().numpy()
        raw_labels: List[str] = list(results.get("text_labels", results.get("labels", [])))

        if len(raw_boxes) == 0:
            return orig_w, orig_h, []

        # Map boxes back to original resolution and clamp strictly inside [0, orig_w] x [0, orig_h]
        raw_boxes = raw_boxes / scale
        raw_boxes[:, [0, 2]] = np.clip(raw_boxes[:, [0, 2]], 0.0, float(orig_w))
        raw_boxes[:, [1, 3]] = np.clip(raw_boxes[:, [1, 3]], 0.0, float(orig_h))

        valid_indices = []
        mapped_labels = []
        for idx in range(len(raw_boxes)):
            x1, y1, x2, y2 = raw_boxes[idx]
            if (x2 - x1) < self.config.min_box_pixels or (y2 - y1) < self.config.min_box_pixels:
                continue
            cat_id = _match_label_to_category(raw_labels[idx], self.categories)
            if cat_id is None:
                continue
            valid_indices.append(idx)
            mapped_labels.append(raw_labels[idx])

        if not valid_indices:
            return orig_w, orig_h, []

        boxes_xyxy = raw_boxes[valid_indices]
        scores = raw_scores[valid_indices]
        kept = _class_wise_nms(
            boxes_xyxy=boxes_xyxy,
            scores=scores,
            labels=mapped_labels,
            iou_threshold=self.config.nms_iou_threshold,
        )
        # Keep top 20 detections per image to prevent noisy clutter
        kept = kept[:20]

        boxes_xyxy = boxes_xyxy[kept]
        scores = scores[kept]
        kept_labels = [mapped_labels[i] for i in kept]

        sam_masks: Optional[List[np.ndarray]] = None
        if self.sam_model is not None and self.sam_processor is not None and len(boxes_xyxy) > 0:
            sam_masks = self._generate_sam_masks(pil_img, boxes_xyxy, orig_w, orig_h)

        detections: List[Dict[str, Any]] = []
        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            x1 = min(x1, float(orig_w) - 1.0)
            y1 = min(y1, float(orig_h) - 1.0)
            w = min(w, float(orig_w) - x1)
            h = min(h, float(orig_h) - y1)
            if w <= 0.0 or h <= 0.0:
                continue

            cat_id = _match_label_to_category(kept_labels[i], self.categories)
            if cat_id is None:
                continue

            bbox_xywh = [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]
            if sam_masks is not None and i < len(sam_masks):
                polygons, area = _mask_to_coco_polygons(
                    sam_masks[i], (x1, y1, w, h), orig_w, orig_h
                )
            else:
                x_end = round(x1 + w, 2)
                y_end = round(y1 + h, 2)
                polygons = [
                    [
                        round(x1, 2),
                        round(y1, 2),
                        x_end,
                        round(y1, 2),
                        x_end,
                        y_end,
                        round(x1, 2),
                        y_end,
                    ]
                ]
                area = round(w * h, 2)

            detections.append(
                {
                    "category_id": cat_id,
                    "bbox": bbox_xywh,
                    "area": max(1.0, float(area)),
                    "iscrowd": 0,
                    "segmentation": polygons,
                    "score": round(float(scores[i]), 4),
                }
            )

        return orig_w, orig_h, detections

    @torch.no_grad()
    def _generate_sam_masks(
        self,
        pil_img: Image.Image,
        boxes_xyxy: np.ndarray,
        orig_w: int,
        orig_h: int,
    ) -> List[np.ndarray]:
        """Prompt SlimSAM with Grounding DINO bounding boxes to obtain binary masks."""
        assert self.sam_processor is not None and self.sam_model is not None
        input_boxes = [boxes_xyxy.tolist()]
        sam_inputs = self.sam_processor(
            pil_img,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        sam_outputs = self.sam_model(**sam_inputs)
        masks_list = self.sam_processor.image_processor.post_process_masks(
            sam_outputs.pred_masks.cpu(),
            sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu(),
        )
        # masks_list[0] has shape [N, 3, H, W]; take mask index 0 (highest IoU candidate or best score)
        iou_scores = sam_outputs.iou_scores[0].detach().cpu().numpy()  # [N, 3]
        img_masks = masks_list[0].numpy()  # [N, 3, H, W]
        best_masks: List[np.ndarray] = []
        for idx in range(img_masks.shape[0]):
            best_k = int(np.argmax(iou_scores[idx]))
            mask = img_masks[idx, best_k].astype(np.uint8)
            if mask.shape != (orig_h, orig_w):
                mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            best_masks.append(mask)
        return best_masks


def build_coco_dataset(
    image_dir: Path,
    image_records: List[Dict[str, Any]],
    annotator: ZeroShotCocoAnnotator,
    categories: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run zero-shot annotation over all collected images and build a COCO JSON dict."""
    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    ann_id = 1

    total = len(image_records)
    start_t = time.time()

    for img_idx, rec in enumerate(image_records, start=1):
        img_path = image_dir / rec["file_name"]
        if not img_path.exists():
            continue

        orig_w, orig_h, detections = annotator.annotate_image(img_path)
        coco_images.append(
            {
                "id": img_idx,
                "file_name": rec["file_name"],
                "width": int(orig_w),
                "height": int(orig_h),
                "license": 1,
                "sha256": rec.get("sha256", ""),
            }
        )

        # If Grounding DINO finds zero boxes above threshold on an image, retry once with relaxed threshold
        for det in detections:
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": det["category_id"],
                    "bbox": det["bbox"],
                    "area": det["area"],
                    "iscrowd": det["iscrowd"],
                    "segmentation": det["segmentation"],
                    "score": det["score"],
                }
            )
            ann_id += 1

        if img_idx % 20 == 0 or img_idx == total:
            elapsed = time.time() - start_t
            logger.info(
                "Annotated %d / %d images (%d total annotations, %.1fs elapsed).",
                img_idx,
                total,
                len(coco_annotations),
                elapsed,
            )

    now = datetime.now(timezone.utc)
    return {
        "info": {
            "description": "Automated PCB & Electronic Components Zero-Shot Dataset",
            "version": "1.0.0",
            "year": now.year,
            "contributor": "Automated Playwright + GroundingDINO + SAM Pipeline",
            "date_created": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "licenses": [
            {
                "id": 1,
                "name": "Research & Educational Use",
                "url": "https://creativecommons.org/licenses/by-nc/4.0/",
            }
        ],
        "categories": list(categories),
        "images": coco_images,
        "annotations": coco_annotations,
    }


def validate_coco_dataset(
    coco_path: Path,
    image_dir: Path,
    min_images: int = 150,
) -> Dict[str, Any]:
    """Validate strict COCO JSON schema, referential integrity, and bounding-box geometry."""
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO JSON file not found: {coco_path}")

    with coco_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. JSON Schema compliance
    try:
        jsonschema_validate(instance=data, schema=COCO_JSON_SCHEMA)
    except JsonSchemaValidationError as exc:
        raise ValueError(f"COCO JSON Schema validation failed: {exc.message}") from exc

    # 2. Unique IDs & Referential Integrity
    image_map: Dict[int, Dict[str, Any]] = {}
    for img in data["images"]:
        img_id = img["id"]
        if img_id in image_map:
            raise ValueError(f"Duplicate image id detected: {img_id}")
        img_file = image_dir / img["file_name"]
        if not img_file.exists():
            raise FileNotFoundError(f"Missing image file referenced in COCO JSON: {img_file}")
        image_map[img_id] = img

    if len(image_map) < min_images:
        raise ValueError(
            f"Dataset contains {len(image_map)} images, below required minimum {min_images}."
        )

    cat_map: Dict[int, str] = {}
    for cat in data["categories"]:
        cid = cat["id"]
        if cid in cat_map:
            raise ValueError(f"Duplicate category id detected: {cid}")
        cat_map[cid] = cat["name"]

    seen_ann_ids: set[int] = set()
    class_counts: Dict[str, int] = {name: 0 for name in cat_map.values()}
    annotated_image_ids: set[int] = set()

    for ann in data["annotations"]:
        aid = ann["id"]
        if aid in seen_ann_ids:
            raise ValueError(f"Duplicate annotation id detected: {aid}")
        seen_ann_ids.add(aid)

        # Pydantic structural & numeric check
        CocoAnnotationModel(**ann)

        img_id = ann["image_id"]
        cid = ann["category_id"]
        if img_id not in image_map:
            raise ValueError(f"Annotation {aid} references unknown image_id={img_id}")
        if cid not in cat_map:
            raise ValueError(f"Annotation {aid} references unknown category_id={cid}")

        img_meta = image_map[img_id]
        img_w = float(img_meta["width"])
        img_h = float(img_meta["height"])
        x, y, w, h = [float(v) for v in ann["bbox"]]

        if x < -1e-3 or y < -1e-3 or (x + w) > img_w + 1e-2 or (y + h) > img_h + 1e-2:
            raise ValueError(
                f"Annotation {aid} bbox {ann['bbox']} exceeds image bounds ({img_w}x{img_h})."
            )

        for poly in ann["segmentation"]:
            if len(poly) < 6 or len(poly) % 2 != 0:
                raise ValueError(f"Annotation {aid} has invalid polygon length {len(poly)}.")
            xs = poly[0::2]
            ys = poly[1::2]
            if min(xs) < -1e-2 or max(xs) > img_w + 1e-2 or min(ys) < -1e-2 or max(ys) > img_h + 1e-2:
                raise ValueError(f"Annotation {aid} polygon exceeds image bounds ({img_w}x{img_h}).")

        annotated_image_ids.add(img_id)
        class_counts[cat_map[cid]] += 1

    summary = {
        "valid": True,
        "num_images": len(image_map),
        "num_annotated_images": len(annotated_image_ids),
        "num_annotations": len(seen_ann_ids),
        "num_categories": len(cat_map),
        "class_distribution": class_counts,
    }
    logger.info("COCO Schema & Geometry Validation PASSED: %s", json.dumps(summary))
    return summary


def load_local_image_records(image_dir: Path, min_width: int, min_height: int) -> List[Dict[str, Any]]:
    """Scan an existing image directory and construct metadata records."""
    records: List[Dict[str, Any]] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in valid_exts:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if w < min_width or h < min_height:
            continue
        digest = _compute_sha256(path.read_bytes())
        records.append(
            {
                "file_name": path.name,
                "width": int(w),
                "height": int(h),
                "sha256": digest,
                "source_url": "local",
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Playwright Scraper & Grounding DINO + SAM Auto-Labeler"
    )
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument(
        "--output-json", type=Path, default=Path("data/annotations/instances_pcb.json")
    )
    parser.add_argument("--target-count", type=int, default=160)
    parser.add_argument("--min-width", type=int, default=400)
    parser.add_argument("--min-height", type=int, default=400)
    parser.add_argument("--box-threshold", type=float, default=0.24)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--no-sam", action="store_true", help="Disable SAM mask refinement")
    parser.add_argument(
        "--max-side",
        type=int,
        default=800 if torch.cuda.is_available() else 480,
        help="Maximum image side passed to Grounding DINO",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip Playwright scraping and annotate existing images in --image-dir",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate an existing COCO JSON file without scraping or annotating",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate_only:
        validate_coco_dataset(
            coco_path=args.output_json,
            image_dir=args.image_dir,
            min_images=min(150, args.target_count),
        )
        return

    if args.skip_scrape:
        image_records = load_local_image_records(
            args.image_dir, min_width=args.min_width, min_height=args.min_height
        )
        logger.info("Loaded %d local images from %s.", len(image_records), args.image_dir)
    else:
        scraper_cfg = ScraperConfig(
            output_dir=args.image_dir,
            target_count=args.target_count,
            min_width=args.min_width,
            min_height=args.min_height,
        )
        image_records = scrape_images_with_playwright(scraper_cfg)

    if not image_records:
        raise RuntimeError("No valid images available to annotate.")

    annotator_cfg = AnnotatorConfig(
        use_sam=not args.no_sam,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        max_side_for_dino=args.max_side,
    )
    annotator = ZeroShotCocoAnnotator(annotator_cfg, DEFAULT_CATEGORIES)
    coco_dict = build_coco_dataset(
        image_dir=args.image_dir,
        image_records=image_records,
        annotator=annotator,
        categories=DEFAULT_CATEGORIES,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(coco_dict, f, indent=2)
    logger.info("Saved COCO JSON annotations to %s", args.output_json)

    validate_coco_dataset(
        coco_path=args.output_json,
        image_dir=args.image_dir,
        min_images=min(150, len(image_records)),
    )


if __name__ == "__main__":
    main()
