"""Phase 1: scrape images (Playwright), zero-shot annotate (Grounding DINO,
optionally SAM masks), write + validate COCO JSON.

Usage
-----
    python collect_and_annotate.py scrape   --out-dir data/images --target 180
    python collect_and_annotate.py annotate --images-dir data/images --out data/annotations.json
    python collect_and_annotate.py validate --ann data/annotations.json --images-dir data/images

Heavy dependencies (playwright, torch, transformers) are imported lazily so the
validation code and the unit tests run without them.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import urlencode, urljoin

import cv2
import numpy as np

log = logging.getLogger("collect")

SEARCH_URL = "https://commons.wikimedia.org/w/index.php"
# Wikimedia asks scrapers to send an identifying User-Agent. Put your contact here.
USER_AGENT = "InternAssignmentBot/0.1 (educational project; contact: your-email@example.com)"
DEFAULT_QUERIES = [
    "industrial robot arm",
    "robotic arm factory",
    "robot gripper end effector",
    "KUKA robot",
    "FANUC robot",
    "ABB industrial robot",
    "welding robot",
]
DEFAULT_CLASSES = ["robotic arm", "gripper", "robot base"]
GROUNDING_DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam-vit-base"


# --------------------------------------------------------------------------- #
# Scraping
# --------------------------------------------------------------------------- #
def dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """64-bit difference hash for near-duplicate detection."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _search_results(page, query: str, offset: int, limit: int = 50) -> List[str]:
    params = {
        "search": query, "title": "Special:Search", "profile": "images",
        "fulltext": 1, "ns6": 1, "limit": limit, "offset": offset,
    }
    page.goto(f"{SEARCH_URL}?{urlencode(params)}", wait_until="domcontentloaded")
    return page.eval_on_selector_all(".mw-search-result-heading a", "els => els.map(e => e.href)")


def _original_url(page, file_page_url: str) -> Optional[str]:
    page.goto(file_page_url, wait_until="domcontentloaded")
    for selector in (".fullMedia a.internal", ".fullImageLink a"):
        el = page.query_selector(selector)
        if el and el.get_attribute("href"):
            return urljoin(page.url, el.get_attribute("href"))
    return None


def scrape(out_dir: Path, queries: Sequence[str], target: int, min_side: int,
           max_side: int, delay: float, pages_per_query: int) -> None:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest: Dict[str, dict] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    hashes = []
    for f in sorted(out_dir.glob("*.jpg")):
        img = cv2.imread(str(f))
        if img is not None:
            hashes.append(dhash(img))
    seen_pages = {v["source_page"] for v in manifest.values()}
    saved = len(manifest)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        for query in queries:
            for page_no in range(pages_per_query):
                if saved >= target:
                    break
                try:
                    file_pages = _search_results(page, query, offset=page_no * 50)
                except Exception as exc:  # network/selector problems should not kill the run
                    log.warning("search failed (%s, page %d): %s", query, page_no, exc)
                    break
                if not file_pages:
                    break
                for fp in file_pages:
                    if saved >= target:
                        break
                    if fp in seen_pages:
                        continue
                    seen_pages.add(fp)
                    time.sleep(delay)
                    try:
                        url = _original_url(page, fp)
                        if not url or not url.lower().split("?")[0].endswith((".jpg", ".jpeg", ".png")):
                            continue
                        resp = context.request.get(url, timeout=60_000)
                        if not resp.ok:
                            continue
                        img = cv2.imdecode(np.frombuffer(resp.body(), np.uint8), cv2.IMREAD_COLOR)
                    except Exception as exc:
                        log.warning("download failed (%s): %s", fp, exc)
                        continue
                    if img is None or min(img.shape[:2]) < min_side:
                        continue
                    scale = max_side / max(img.shape[:2])
                    if scale < 1:
                        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    h = dhash(img)
                    if any(hamming(h, o) <= 4 for o in hashes):
                        continue
                    hashes.append(h)
                    name = f"img_{saved:04d}.jpg"
                    cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    manifest[name] = {"source_page": fp, "source_url": url, "query": query,
                                      "width": img.shape[1], "height": img.shape[0]}
                    saved += 1
                    log.info("saved %s (%d/%d)", name, saved, target)
                    manifest_path.write_text(json.dumps(manifest, indent=2))
                time.sleep(delay)
        browser.close()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("done: %d images in %s", saved, out_dir)


# --------------------------------------------------------------------------- #
# Auto-labelling
# --------------------------------------------------------------------------- #
def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0]); y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2]); y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def _match_class(label: str, classes: Sequence[str]) -> Optional[int]:
    """Map a Grounding DINO text span to a class index (longest name contained in it)."""
    label = label.lower().strip()
    best, best_len = None, 0
    for i, name in enumerate(classes):
        if name in label and len(name) > best_len:
            best, best_len = i, len(name)
    return best


def _grounded_post_process(processor, outputs, input_ids, thr, text_thr, size):
    """transformers renamed ``box_threshold`` -> ``threshold`` across versions."""
    fn = processor.post_process_grounded_object_detection
    try:
        res = fn(outputs, input_ids, threshold=thr, text_threshold=text_thr, target_sizes=[size])[0]
    except TypeError:
        res = fn(outputs, input_ids, box_threshold=thr, text_threshold=text_thr, target_sizes=[size])[0]
    labels = res.get("text_labels", res["labels"])
    return res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), [str(l) for l in labels]


def polygon_from_mask(mask: np.ndarray) -> List[List[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
    return [c.astype(float).flatten().tolist()] if len(c) >= 3 else []


def annotate(images_dir: Path, out_json: Path, classes: Sequence[str], box_thr: float,
             text_thr: float, nms_iou: float, max_per_image: int, with_sam: bool) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(GROUNDING_DINO_ID)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_ID).to(device).eval()
    sam = sam_proc = None
    if with_sam:
        from transformers import SamModel, SamProcessor
        sam_proc = SamProcessor.from_pretrained(SAM_ID)
        sam = SamModel.from_pretrained(SAM_ID).to(device).eval()

    prompt = ". ".join(c.lower() for c in classes) + "."
    categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(classes)]
    images, annotations = [], []
    ann_id = 1

    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_id, path in enumerate(files, start=1):
        pil = Image.open(path).convert("RGB")
        w, h = pil.size
        images.append({"id": img_id, "file_name": path.name, "width": w, "height": h})

        inputs = processor(images=pil, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = dino(**inputs)
        boxes, scores, labels = _grounded_post_process(
            processor, outputs, inputs.input_ids, box_thr, text_thr, (h, w))

        cls_idx = np.array([(_match_class(l, classes) if _match_class(l, classes) is not None else -1)
                            for l in labels], dtype=int)
        valid = cls_idx >= 0
        boxes, scores, cls_idx = boxes[valid], scores[valid], cls_idx[valid]
        if len(boxes):
            boxes = np.clip(boxes, [0, 0, 0, 0], [w, h, w, h])
            wh = boxes[:, 2:] - boxes[:, :2]
            ok = (wh[:, 0] >= 4) & (wh[:, 1] >= 4)
            boxes, scores, cls_idx = boxes[ok], scores[ok], cls_idx[ok]

        keep: List[int] = []
        for c in np.unique(cls_idx):  # per-class NMS
            idx = np.nonzero(cls_idx == c)[0]
            keep += [int(idx[k]) for k in nms_numpy(boxes[idx], scores[idx], nms_iou)]
        keep = sorted(keep, key=lambda i: -scores[i])[:max_per_image]

        masks = None
        if sam is not None and keep:
            sam_in = sam_proc(pil, input_boxes=[boxes[keep].tolist()], return_tensors="pt").to(device)
            with torch.no_grad():
                sam_out = sam(**sam_in, multimask_output=False)
            masks = sam_proc.image_processor.post_process_masks(
                sam_out.pred_masks.cpu(), sam_in["original_sizes"].cpu(),
                sam_in["reshaped_input_sizes"].cpu())[0][:, 0].numpy()  # (K, H, W) bool

        for k, i in enumerate(keep):
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            seg, area = [], (x2 - x1) * (y2 - y1)
            if masks is not None:
                seg = polygon_from_mask(masks[k])
                if seg:
                    area = float(masks[k].sum())
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": int(cls_idx[i]) + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round(area, 2), "iscrowd": 0, "segmentation": seg,
                "score": round(float(scores[i]), 4),  # extra field: DINO confidence
            })
            ann_id += 1
        log.info("%s: %d boxes", path.name, len(keep))

    coco = {
        "info": {"description": "Auto-labelled with Grounding DINO", "prompt": prompt,
                 "box_threshold": box_thr, "text_threshold": text_thr},
        "images": images, "annotations": annotations, "categories": categories,
    }
    errors = validate_coco(coco, images_dir)
    if errors:
        raise SystemExit("COCO validation failed:\n" + "\n".join(errors[:20]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco, indent=2))
    log.info("wrote %s (%d images, %d annotations)", out_json, len(images), len(annotations))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_coco(coco: dict, images_dir: Optional[Path] = None, tol: float = 1.0) -> List[str]:
    """Return a list of schema/consistency errors (empty list == valid)."""
    errors: List[str] = []
    for key in ("images", "annotations", "categories"):
        if key not in coco or not isinstance(coco[key], list):
            errors.append(f"missing or non-list top-level key '{key}'")
    if errors:
        return errors

    img_by_id: Dict[int, dict] = {}
    for im in coco["images"]:
        for k in ("id", "file_name", "width", "height"):
            if k not in im:
                errors.append(f"image {im.get('id')} missing '{k}'")
        if im.get("id") in img_by_id:
            errors.append(f"duplicate image id {im.get('id')}")
        img_by_id[im.get("id")] = im
        if images_dir is not None and "file_name" in im and not (images_dir / im["file_name"]).exists():
            errors.append(f"image file not found: {im['file_name']}")

    cat_ids = set()
    for c in coco["categories"]:
        if "id" not in c or "name" not in c:
            errors.append(f"category missing id/name: {c}")
        elif c["id"] in cat_ids:
            errors.append(f"duplicate category id {c['id']}")
        cat_ids.add(c.get("id"))

    seen = set()
    for a in coco["annotations"]:
        aid = a.get("id")
        for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"):
            if k not in a:
                errors.append(f"annotation {aid} missing '{k}'")
        if aid in seen:
            errors.append(f"duplicate annotation id {aid}")
        seen.add(aid)
        if a.get("image_id") not in img_by_id:
            errors.append(f"annotation {aid}: unknown image_id {a.get('image_id')}")
            continue
        if a.get("category_id") not in cat_ids:
            errors.append(f"annotation {aid}: unknown category_id {a.get('category_id')}")
        bbox = a.get("bbox")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            errors.append(f"annotation {aid}: bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        im = img_by_id[a["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"annotation {aid}: non-positive box size {bbox}")
        if x < -tol or y < -tol or x + w > im["width"] + tol or y + h > im["height"] + tol:
            errors.append(f"annotation {aid}: bbox {bbox} outside {im['width']}x{im['height']}")
        if a.get("area", 0) <= 0:
            errors.append(f"annotation {aid}: non-positive area")
        seg = a.get("segmentation")
        if seg:
            if not isinstance(seg, list) or any(len(p) < 6 or len(p) % 2 for p in seg):
                errors.append(f"annotation {aid}: malformed polygon segmentation")
    return errors


def cmd_validate(ann: Path, images_dir: Optional[Path]) -> int:
    coco = json.loads(ann.read_text())
    errors = validate_coco(coco, images_dir)
    try:  # second opinion from the reference implementation, if installed
        from pycocotools.coco import COCO
        COCO(str(ann))
        log.info("pycocotools loaded the file successfully")
    except ImportError:
        log.info("pycocotools not installed; skipped reference check")
    except Exception as exc:
        errors.append(f"pycocotools failed to load file: {exc}")
    if errors:
        print(f"INVALID: {len(errors)} problem(s)")
        for e in errors[:50]:
            print(" -", e)
        return 1
    print(f"OK: {len(coco['images'])} images, {len(coco['annotations'])} annotations, "
          f"{len(coco['categories'])} categories")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape")
    s.add_argument("--out-dir", type=Path, default=Path("data/images"))
    s.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    s.add_argument("--target", type=int, default=180, help="aim above 150 to leave room for rejects")
    s.add_argument("--min-side", type=int, default=600)
    s.add_argument("--max-side", type=int, default=1600)
    s.add_argument("--delay", type=float, default=1.0)
    s.add_argument("--pages-per-query", type=int, default=4)

    a = sub.add_parser("annotate")
    a.add_argument("--images-dir", type=Path, default=Path("data/images"))
    a.add_argument("--out", type=Path, default=Path("data/annotations.json"))
    a.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    a.add_argument("--box-threshold", type=float, default=0.30)
    a.add_argument("--text-threshold", type=float, default=0.25)
    a.add_argument("--nms-iou", type=float, default=0.6)
    a.add_argument("--max-per-image", type=int, default=20)
    a.add_argument("--with-sam", action="store_true", help="also generate polygon masks with SAM")

    v = sub.add_parser("validate")
    v.add_argument("--ann", type=Path, default=Path("data/annotations.json"))
    v.add_argument("--images-dir", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "scrape":
        scrape(args.out_dir, args.queries, args.target, args.min_side, args.max_side,
               args.delay, args.pages_per_query)
    elif args.cmd == "annotate":
        annotate(args.images_dir, args.out, [c.lower() for c in args.classes], args.box_threshold,
                 args.text_threshold, args.nms_iou, args.max_per_image, args.with_sam)
    else:
        return cmd_validate(args.ann, args.images_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
