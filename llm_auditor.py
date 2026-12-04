"""Phase 3: Agentic RAG Data Auditor with FAISS Vector Store & LLM Tool Calling.

This module implements:
1. Context ingestion & structured chunking of both the COCO JSON annotations and
   the PyTorch training metrics log (`logs/training_metrics.json`).
2. Dense semantic indexing using `sentence-transformers` (`all-MiniLM-L6-v2`) and
   FAISS (`IndexFlatIP`) for cosine-similarity retrieval.
3. Custom Python analytical tools exposed via standard JSON tool schemas:
   - `compute_bbox_area_and_size_anomalies`: computes bbox/mask areas, area ratios,
     suspiciously small/large boxes, extreme aspect ratios, and empty images.
   - `analyze_class_imbalance`: computes class distribution, imbalance ratios, and
     per-category area/confidence stats.
   - `inspect_image_annotations`: inspects all detections for a specific image.
   - `analyze_training_dynamics`: inspects train/val loss curves, overfitting gaps,
     and detection/segmentation metrics.
4. Multi-turn Agentic Tool-Calling loop supporting both OpenAI-compatible APIs
   (`OPENAI_API_KEY` / `GEMINI_API_KEY`) and local open-weights HuggingFace models
   (`Qwen/Qwen2.5-1.5B-Instruct` with native chat-template tool calling).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("llm_auditor")


@dataclass
class DocumentChunk:
    """Single retrievable chunk stored in the vector index."""

    chunk_id: str
    source_type: str
    text: str
    metadata: Dict[str, Any]


class AuditToolkit:
    """Deterministic Python analytical tools operating over COCO JSON and training logs."""

    def __init__(self, coco_json_path: Path, metrics_json_path: Path) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.metrics_json_path = Path(metrics_json_path)

        with self.coco_json_path.open("r", encoding="utf-8") as f:
            self.coco: Dict[str, Any] = json.load(f)

        if self.metrics_json_path.exists():
            with self.metrics_json_path.open("r", encoding="utf-8") as f:
                self.metrics: Dict[str, Any] = json.load(f)
        else:
            self.metrics = {}

        self.images_by_id: Dict[int, Dict[str, Any]] = {
            int(img["id"]): img for img in self.coco.get("images", [])
        }
        self.cats_by_id: Dict[int, str] = {
            int(cat["id"]): str(cat["name"]) for cat in self.coco.get("categories", [])
        }

    def compute_bbox_area_and_size_anomalies(
        self,
        min_area_px: float = 400.0,
        min_area_ratio: float = 0.002,
        max_area_ratio: float = 0.92,
        max_aspect_ratio: float = 8.0,
        limit_examples: int = 10,
    ) -> Dict[str, Any]:
        """Parse COCO annotations, compute bbox areas/ratios, and flag size anomalies."""
        annotations = self.coco.get("annotations", [])
        if not annotations:
            return {"error": "No annotations found in COCO JSON."}

        bbox_areas: List[float] = []
        area_ratios: List[float] = []
        small_boxes: List[Dict[str, Any]] = []
        huge_boxes: List[Dict[str, Any]] = []
        extreme_aspect_boxes: List[Dict[str, Any]] = []
        annotated_img_ids: set[int] = set()

        for ann in annotations:
            img_id = int(ann["image_id"])
            annotated_img_ids.add(img_id)
            img = self.images_by_id.get(img_id, {})
            img_w = max(1.0, float(img.get("width", 1)))
            img_h = max(1.0, float(img.get("height", 1)))
            img_area = img_w * img_h

            x, y, w, h = [float(v) for v in ann["bbox"]]
            bbox_area = max(0.0, w * h)
            ratio = bbox_area / img_area
            aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))

            bbox_areas.append(bbox_area)
            area_ratios.append(ratio)

            record = {
                "annotation_id": int(ann["id"]),
                "image_id": img_id,
                "file_name": img.get("file_name", "unknown"),
                "category": self.cats_by_id.get(int(ann["category_id"]), "unknown"),
                "bbox_xywh": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                "bbox_area_px": round(bbox_area, 2),
                "image_area_ratio": round(ratio, 6),
                "aspect_ratio": round(aspect, 2),
            }

            if bbox_area < min_area_px or ratio < min_area_ratio:
                small_boxes.append(record)
            if ratio > max_area_ratio:
                huge_boxes.append(record)
            if aspect > max_aspect_ratio:
                extreme_aspect_boxes.append(record)

        small_boxes.sort(key=lambda r: r["bbox_area_px"])
        huge_boxes.sort(key=lambda r: r["image_area_ratio"], reverse=True)
        extreme_aspect_boxes.sort(key=lambda r: r["aspect_ratio"], reverse=True)

        zero_ann_images = [
            {"image_id": int(img["id"]), "file_name": img["file_name"]}
            for img in self.coco.get("images", [])
            if int(img["id"]) not in annotated_img_ids
        ]

        arr_area = np.array(bbox_areas, dtype=np.float64)
        arr_ratio = np.array(area_ratios, dtype=np.float64)

        return {
            "total_images": len(self.images_by_id),
            "images_without_annotations_count": len(zero_ann_images),
            "images_without_annotations_sample": zero_ann_images[:limit_examples],
            "total_annotations": len(annotations),
            "bbox_area_px_stats": {
                "min": round(float(arr_area.min()), 2),
                "p5": round(float(np.percentile(arr_area, 5)), 2),
                "median": round(float(np.median(arr_area)), 2),
                "mean": round(float(arr_area.mean()), 2),
                "p95": round(float(np.percentile(arr_area, 95)), 2),
                "max": round(float(arr_area.max()), 2),
            },
            "area_ratio_stats": {
                "min": round(float(arr_ratio.min()), 6),
                "median": round(float(np.median(arr_ratio)), 6),
                "mean": round(float(arr_ratio.mean()), 6),
                "max": round(float(arr_ratio.max()), 6),
            },
            "thresholds_used": {
                "min_area_px": min_area_px,
                "min_area_ratio": min_area_ratio,
                "max_area_ratio": max_area_ratio,
                "max_aspect_ratio": max_aspect_ratio,
            },
            "suspiciously_small_count": len(small_boxes),
            "suspiciously_small_examples": small_boxes[:limit_examples],
            "oversized_box_count": len(huge_boxes),
            "oversized_box_examples": huge_boxes[:limit_examples],
            "extreme_aspect_count": len(extreme_aspect_boxes),
            "extreme_aspect_examples": extreme_aspect_boxes[:limit_examples],
        }

    def analyze_class_imbalance(self) -> Dict[str, Any]:
        """Compute category counts, percentage shares, imbalance ratio, and per-class stats."""
        annotations = self.coco.get("annotations", [])
        per_cat: Dict[str, Dict[str, Any]] = {
            name: {"count": 0, "areas": [], "scores": []}
            for name in self.cats_by_id.values()
        }

        for ann in annotations:
            cat_name = self.cats_by_id.get(int(ann["category_id"]), "unknown")
            if cat_name not in per_cat:
                per_cat[cat_name] = {"count": 0, "areas": [], "scores": []}
            _, _, w, h = [float(v) for v in ann["bbox"]]
            per_cat[cat_name]["count"] += 1
            per_cat[cat_name]["areas"].append(w * h)
            if "score" in ann:
                per_cat[cat_name]["scores"].append(float(ann["score"]))

        total = max(1, len(annotations))
        breakdown: Dict[str, Dict[str, Any]] = {}
        non_zero_counts: List[int] = []

        for name, info in per_cat.items():
            cnt = info["count"]
            if cnt > 0:
                non_zero_counts.append(cnt)
            areas = np.array(info["areas"], dtype=np.float64) if info["areas"] else np.array([0.0])
            scores = np.array(info["scores"], dtype=np.float64) if info["scores"] else np.array([])
            breakdown[name] = {
                "count": cnt,
                "share_percent": round(100.0 * cnt / total, 2),
                "mean_bbox_area_px": round(float(areas.mean()), 2) if cnt > 0 else 0.0,
                "median_bbox_area_px": round(float(np.median(areas)), 2) if cnt > 0 else 0.0,
                "mean_detector_confidence": round(float(scores.mean()), 4) if len(scores) > 0 else None,
            }

        max_c = max(non_zero_counts) if non_zero_counts else 0
        min_c = min(non_zero_counts) if non_zero_counts else 0
        imbalance_ratio = round(max_c / max(1, min_c), 2) if non_zero_counts else 0.0
        zero_classes = [name for name, d in breakdown.items() if d["count"] == 0]
        sorted_breakdown = dict(
            sorted(breakdown.items(), key=lambda kv: kv[1]["count"], reverse=True)
        )
        ranked = list(sorted_breakdown.items())
        most_freq = f"{ranked[0][0]} ({ranked[0][1]['count']}, {ranked[0][1]['share_percent']}%)" if ranked else "none"
        least_freq = f"{ranked[-1][0]} ({ranked[-1][1]['count']}, {ranked[-1][1]['share_percent']}%)" if ranked else "none"

        return {
            "total_annotations": len(annotations),
            "num_categories": len(self.cats_by_id),
            "most_frequent_class": most_freq,
            "least_frequent_class": least_freq,
            "imbalance_ratio_max_to_min_nonzero": imbalance_ratio,
            "missing_classes_with_zero_instances": zero_classes,
            "per_class_breakdown": sorted_breakdown,
        }

    def inspect_image_annotations(
        self,
        image_id: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve all annotations and resolution metadata for a single image."""
        target_img: Optional[Dict[str, Any]] = None
        if image_id is not None:
            target_img = self.images_by_id.get(int(image_id))
        elif file_name is not None:
            for img in self.images_by_id.values():
                if img["file_name"] == file_name:
                    target_img = img
                    break

        if target_img is None:
            return {"error": f"Image not found (image_id={image_id}, file_name={file_name})."}

        tid = int(target_img["id"])
        img_anns = [ann for ann in self.coco.get("annotations", []) if int(ann["image_id"]) == tid]
        formatted_anns = []
        for ann in img_anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            formatted_anns.append(
                {
                    "annotation_id": int(ann["id"]),
                    "category": self.cats_by_id.get(int(ann["category_id"]), "unknown"),
                    "bbox_xywh": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                    "bbox_area_px": round(w * h, 2),
                    "coco_mask_area": ann.get("area"),
                    "score": ann.get("score"),
                }
            )

        return {
            "image_id": tid,
            "file_name": target_img["file_name"],
            "width": target_img["width"],
            "height": target_img["height"],
            "annotation_count": len(formatted_anns),
            "annotations": formatted_anns,
        }

    def analyze_training_dynamics(self) -> Dict[str, Any]:
        """Analyze loss curves, generalization gap, and detection/mask metrics from logs."""
        epochs = self.metrics.get("epochs", [])
        if not epochs:
            return {"error": "No training epoch records found in training_metrics.json."}

        first = epochs[0]
        last = epochs[-1]
        best_ep_num = self.metrics.get("best_epoch", 1)
        best_ep = next((e for e in epochs if e["epoch"] == best_ep_num), last)

        train_start = first["train_loss"]["total"]
        train_end = last["train_loss"]["total"]
        val_start = first["val_loss"]["total"]
        val_end = last["val_loss"]["total"]
        gen_gap = round(val_end - train_end, 4)

        return {
            "model_architecture": self.metrics.get("model_architecture"),
            "total_parameters": self.metrics.get("total_parameters"),
            "train_images": self.metrics.get("train_images"),
            "val_images": self.metrics.get("val_images"),
            "epochs_completed": len(epochs),
            "early_stopped": self.metrics.get("early_stopped"),
            "best_epoch": best_ep_num,
            "best_val_loss": self.metrics.get("best_val_loss"),
            "best_epoch_metrics": best_ep.get("val_metrics"),
            "train_loss_change": f"{train_start:.4f} -> {train_end:.4f}",
            "val_loss_change": f"{val_start:.4f} -> {val_end:.4f}",
            "final_generalization_gap_val_minus_train": gen_gap,
            "overfitting_signal": gen_gap > 0.35,
            "best_epoch_loss_components": {
                "train": best_ep.get("train_loss"),
                "val": best_ep.get("val_loss"),
            },
        }


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "compute_bbox_area_and_size_anomalies",
            "description": (
                "Parse the COCO JSON annotations to compute exact bounding box pixel areas, "
                "image area ratios, summary percentiles, zero-annotation images, and identify "
                "suspiciously small bounding boxes, oversized boxes, or extreme aspect ratios."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_area_px": {
                        "type": "number",
                        "description": "Minimum pixel area threshold below which a bbox is flagged as small (default 400.0).",
                    },
                    "min_area_ratio": {
                        "type": "number",
                        "description": "Minimum bbox-to-image area ratio threshold (default 0.002).",
                    },
                    "max_area_ratio": {
                        "type": "number",
                        "description": "Maximum bbox-to-image area ratio before flagging as oversized (default 0.92).",
                    },
                    "max_aspect_ratio": {
                        "type": "number",
                        "description": "Maximum width/height or height/width ratio before flagging (default 8.0).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_class_imbalance",
            "description": (
                "Compute per-category annotation counts, share percentages, imbalance ratio, "
                "missing categories, and mean/median bbox areas per class from the COCO JSON."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image_annotations",
            "description": (
                "Inspect all COCO annotations and bounding box areas for a specific image "
                "identified by image_id or file_name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_id": {"type": "integer", "description": "Numeric COCO image ID."},
                    "file_name": {"type": "string", "description": "Image filename (e.g., pcb_0001.jpg)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_training_dynamics",
            "description": (
                "Inspect the PyTorch training metrics log to summarize loss trajectories, "
                "generalization gap, best checkpoint metrics (mIoU, Dice, Precision, Recall, F1), "
                "and early stopping status."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def build_audit_chunks(coco_json_path: Path, metrics_json_path: Path) -> List[DocumentChunk]:
    """Chunk COCO JSON annotations and training metrics log into retrievable text documents."""
    with Path(coco_json_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)

    chunks: List[DocumentChunk] = []
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])
    cat_map = {int(c["id"]): str(c["name"]) for c in categories}

    # 1. Dataset Overview Chunk
    widths = [int(img["width"]) for img in images] or [0]
    heights = [int(img["height"]) for img in images] or [0]
    overview_text = (
        f"COCO Dataset Overview: {coco.get('info', {}).get('description', 'N/A')}. "
        f"Total images: {len(images)}, Total annotations: {len(annotations)}, "
        f"Categories ({len(categories)}): {list(cat_map.values())}. "
        f"Image width range: [{min(widths)}, {max(widths)}] (median {int(np.median(widths))}), "
        f"Image height range: [{min(heights)}, {max(heights)}] (median {int(np.median(heights))}). "
        f"Average annotations per image: {len(annotations) / max(1, len(images)):.2f}."
    )
    chunks.append(
        DocumentChunk(
            chunk_id="coco_overview",
            source_type="coco_metadata",
            text=overview_text,
            metadata={"num_images": len(images), "num_annotations": len(annotations)},
        )
    )

    # 2. Per-Category Summary Chunks
    anns_by_cat: Dict[int, List[Dict[str, Any]]] = {int(c["id"]): [] for c in categories}
    for ann in annotations:
        anns_by_cat.setdefault(int(ann["category_id"]), []).append(ann)

    for cid, cname in cat_map.items():
        cat_anns = anns_by_cat.get(cid, [])
        if cat_anns:
            areas = [float(a["bbox"][2]) * float(a["bbox"][3]) for a in cat_anns]
            scores = [float(a.get("score", 0.0)) for a in cat_anns if "score" in a]
            mean_area = float(np.mean(areas))
            min_area = float(np.min(areas))
            max_area = float(np.max(areas))
            mean_score = float(np.mean(scores)) if scores else 0.0
            txt = (
                f"Category '{cname}' (id={cid}): {len(cat_anns)} instances "
                f"({100.0 * len(cat_anns) / max(1, len(annotations)):.2f}% of dataset). "
                f"BBox area px min={min_area:.1f}, mean={mean_area:.1f}, max={max_area:.1f}. "
                f"Mean auto-labeler confidence={mean_score:.3f}."
            )
        else:
            txt = f"Category '{cname}' (id={cid}): 0 instances (absent from annotations)."
        chunks.append(
            DocumentChunk(
                chunk_id=f"category_{cid}",
                source_type="coco_category",
                text=txt,
                metadata={"category_id": cid, "category_name": cname, "count": len(cat_anns)},
            )
        )

    # 3. Grouped Per-Image Annotation Chunks (8 images per chunk)
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in annotations:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    batch_size = 8
    for start in range(0, len(images), batch_size):
        batch_imgs = images[start : start + batch_size]
        lines = []
        for img in batch_imgs:
            iid = int(img["id"])
            img_anns = anns_by_img.get(iid, [])
            cls_summary: Dict[str, int] = {}
            areas_list = []
            for a in img_anns:
                cname = cat_map.get(int(a["category_id"]), "unknown")
                cls_summary[cname] = cls_summary.get(cname, 0) + 1
                areas_list.append(round(float(a["bbox"][2]) * float(a["bbox"][3]), 1))
            min_a = min(areas_list) if areas_list else 0.0
            max_a = max(areas_list) if areas_list else 0.0
            lines.append(
                f"Image id={iid} ({img['file_name']}, {img['width']}x{img['height']}): "
                f"{len(img_anns)} objects {cls_summary}, bbox_area_range=[{min_a}, {max_a}]."
            )
        chunks.append(
            DocumentChunk(
                chunk_id=f"images_{batch_imgs[0]['id']}_to_{batch_imgs[-1]['id']}",
                source_type="coco_images",
                text="\n".join(lines),
                metadata={"image_ids": [int(i["id"]) for i in batch_imgs]},
            )
        )

    # 4. Training Metrics Chunks
    if Path(metrics_json_path).exists():
        with Path(metrics_json_path).open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        train_overview = (
            f"Training Run Summary: architecture={metrics.get('model_architecture')}, "
            f"params={metrics.get('total_parameters')}, device={metrics.get('device')}, "
            f"train_images={metrics.get('train_images')}, val_images={metrics.get('val_images')}, "
            f"best_epoch={metrics.get('best_epoch')}, best_val_loss={metrics.get('best_val_loss')}, "
            f"early_stopped={metrics.get('early_stopped')}."
        )
        chunks.append(
            DocumentChunk(
                chunk_id="training_summary",
                source_type="training_metrics",
                text=train_overview,
                metadata={"best_epoch": metrics.get("best_epoch")},
            )
        )

        for ep in metrics.get("epochs", []):
            ep_txt = (
                f"Epoch {ep['epoch']}: lr={ep['lr']}, duration={ep['duration_sec']}s, "
                f"train_loss={ep['train_loss']}, val_loss={ep['val_loss']}, "
                f"val_metrics={ep['val_metrics']}, is_best={ep['is_best_checkpoint']}."
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=f"epoch_{ep['epoch']}",
                    source_type="training_epoch",
                    text=ep_txt,
                    metadata={"epoch": ep["epoch"]},
                )
            )

    return chunks


class FAISSVectorStore:
    """Dense vector store backed by SentenceTransformers + FAISS IndexFlatIP."""

    def __init__(
        self,
        chunks: List[DocumentChunk],
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.chunks = chunks
        logger.info("Loading embedding model '%s'...", embed_model_name)
        self.embedder = SentenceTransformer(embed_model_name, device="cpu")
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        logger.info("Indexed %d chunks into FAISS IndexFlatIP (dim=%d).", len(chunks), dim)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve top-k semantically relevant chunks via cosine similarity."""
        q_emb = self.embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        q_emb = np.asarray(q_emb, dtype=np.float32)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_emb, k)
        results: List[Tuple[DocumentChunk, float]] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results


class LocalHFToolCallingAgent:
    """Local open-weights LLM agent using HuggingFace transformers chat-template tool calling."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading local HuggingFace tool-calling LLM '%s' on %s...", model_id, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.model.eval()

    @staticmethod
    def _parse_tool_calls(text: str) -> List[Dict[str, Any]]:
        """Parse `<tool_call>{...}</tool_call>` blocks emitted by Qwen2.5 chat template."""
        calls: List[Dict[str, Any]] = []
        matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
        for m in matches:
            try:
                parsed = json.loads(m)
                if "name" in parsed:
                    calls.append(
                        {
                            "name": parsed["name"],
                            "arguments": parsed.get("arguments", {}),
                        }
                    )
            except json.JSONDecodeError:
                continue
        return calls

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        prompt_text = self.tokenizer.apply_chat_template(messages, **kwargs)
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        tool_calls = self._parse_tool_calls(raw_reply) if tools else []
        clean_text = re.sub(r"<tool_call>.*?</tool_call>", "", raw_reply, flags=re.DOTALL).strip()
        return {"content": clean_text, "tool_calls": tool_calls, "raw": raw_reply}


class AgenticDataAuditor:
    """RAG + Tool-Calling Auditor combining FAISS retrieval and Python tool execution."""

    SYSTEM_PROMPT = (
        "You are an expert ML Data & Training Quality Auditor. "
        "You receive retrieved context chunks from a COCO JSON dataset and a PyTorch training log, "
        "and you also have access to exact Python analytical tools. "
        "Whenever a question asks about bounding box areas, suspiciously small/large boxes, "
        "class imbalance, specific image annotations, or training metrics/convergence, "
        "call the appropriate Python tool(s) with any query-specified thresholds (e.g., min_area_px, "
        "min_area_ratio), calling each needed tool once, then write a concise, accurate answer "
        "citing only the exact numbers returned by the tools and retrieved RAG chunks."
    )

    def __init__(
        self,
        coco_json_path: Path,
        metrics_json_path: Path,
        backend: str = "auto",
        openai_model: str = "gpt-4o-mini",
        local_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    ) -> None:
        local_env = Path(__file__).resolve().parent / ".env"
        if local_env.exists():
            load_dotenv(dotenv_path=local_env)
        self.toolkit = AuditToolkit(coco_json_path, metrics_json_path)
        self.chunks = build_audit_chunks(coco_json_path, metrics_json_path)
        self.vector_store = FAISSVectorStore(self.chunks)

        self.tool_dispatch: Dict[str, Callable[..., Dict[str, Any]]] = {
            "compute_bbox_area_and_size_anomalies": self.toolkit.compute_bbox_area_and_size_anomalies,
            "analyze_class_imbalance": self.toolkit.analyze_class_imbalance,
            "inspect_image_annotations": self.toolkit.inspect_image_annotations,
            "analyze_training_dynamics": self.toolkit.analyze_training_dynamics,
        }

        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if backend == "auto":
            self.backend = "openai" if api_key else "local"
        else:
            self.backend = backend

        self.openai_client: Optional[OpenAI] = None
        self.openai_model = openai_model
        self.local_agent: Optional[LocalHFToolCallingAgent] = None

        if self.backend == "openai":
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY (or GEMINI_API_KEY) is required for openai backend.")
            base_url = os.environ.get("OPENAI_BASE_URL")
            if not os.environ.get("OPENAI_API_KEY") and os.environ.get("GEMINI_API_KEY"):
                base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
                if self.openai_model == "gpt-4o-mini":
                    self.openai_model = "gemini-2.5-flash"
            self.openai_client = OpenAI(api_key=api_key, base_url=base_url)
            logger.info("Initialized OpenAI-compatible agent backend (model=%s).", self.openai_model)
        else:
            self.local_agent = LocalHFToolCallingAgent(model_id=local_model)

    def _execute_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        fn = self.tool_dispatch.get(name)
        if fn is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        try:
            result = fn(**arguments)
            return json.dumps(result, indent=2)
        except Exception as exc:
            return json.dumps({"error": f"Tool execution error in {name}: {exc}"})

    def ask(self, query: str, top_k: int = 5, max_tool_rounds: int = 4) -> Dict[str, Any]:
        """Run RAG retrieval + iterative tool-calling loop for a user query."""
        retrieved = self.vector_store.retrieve(query, top_k=top_k)
        context_block = "\n\n".join(
            f"[{chunk.chunk_id} | {chunk.source_type} | sim={score:.3f}]\n{chunk.text}"
            for chunk, score in retrieved
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Retrieved Context (FAISS top-{len(retrieved)} chunks):\n"
                    f"{context_block}\n\n"
                    f"User Question: {query}"
                ),
            },
        ]

        tool_trace: List[Dict[str, Any]] = []
        final_answer = ""

        if self.backend == "openai":
            assert self.openai_client is not None
            for _ in range(max_tool_rounds):
                resp = self.openai_client.chat.completions.create(
                    model=self.openai_model,
                    messages=messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=0.1,
                )
                msg = resp.choices[0].message
                if msg.tool_calls:
                    messages.append(msg.model_dump(exclude_none=True))
                    for tc in msg.tool_calls:
                        t_name = tc.function.name
                        t_args = json.loads(tc.function.arguments or "{}")
                        t_out = self._execute_tool(t_name, t_args)
                        tool_trace.append(
                            {
                                "tool_name": t_name,
                                "arguments": t_args,
                                "output_preview": json.loads(t_out),
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": t_out,
                            }
                        )
                else:
                    final_answer = msg.content or ""
                    break
        else:
            assert self.local_agent is not None
            executed_keys: set[str] = set()
            for _ in range(max_tool_rounds):
                turn = self.local_agent.generate(messages, TOOL_SCHEMAS)
                new_calls = []
                for tc in turn["tool_calls"]:
                    t_name = tc["name"]
                    t_args = tc["arguments"] if isinstance(tc["arguments"], dict) else {}
                    sig = f"{t_name}:{json.dumps(t_args, sort_keys=True)}"
                    if sig not in executed_keys:
                        executed_keys.add(sig)
                        new_calls.append((t_name, t_args))

                if new_calls:
                    messages.append({"role": "assistant", "content": turn["raw"]})
                    for t_name, t_args in new_calls:
                        t_out = self._execute_tool(t_name, t_args)
                        tool_trace.append(
                            {
                                "tool_name": t_name,
                                "arguments": t_args,
                                "output_preview": json.loads(t_out),
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "name": t_name,
                                "content": t_out,
                            }
                        )
                elif turn["content"]:
                    final_answer = turn["content"]
                    break
                else:
                    break

            if not final_answer:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Now synthesize the final audit answer directly from the tool outputs "
                            "and retrieved chunks above. Cite exact numbers accurately."
                        ),
                    }
                )
                synth = self.local_agent.generate(messages, tools=None)
                final_answer = synth["content"]

        return {
            "query": query,
            "backend": self.backend,
            "retrieved_chunks": [
                {"chunk_id": c.chunk_id, "source_type": c.source_type, "similarity": round(s, 4)}
                for c, s in retrieved
            ],
            "tool_calls": tool_trace,
            "answer": final_answer,
        }


DEMO_QUERIES: List[str] = [
    (
        "Audit the bounding box geometry in our COCO dataset: compute exact bounding box areas, "
        "identify any suspiciously small bounding boxes (< 600 px^2 or < 0.003 image area ratio), "
        "and report whether any images lack annotations."
    ),
    (
        "Check the dataset for class imbalance across all categories and correlate it with our "
        "PyTorch model's validation performance and training loss dynamics."
    ),
]


def run_demo(auditor: AgenticDataAuditor, output_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Execute the multi-scenario RAG + tool-calling audit demonstration."""
    results: List[Dict[str, Any]] = []
    for idx, query in enumerate(DEMO_QUERIES, start=1):
        print("=" * 80)
        print(f"DEMO SCENARIO {idx}: {query}")
        print("=" * 80)
        res = auditor.ask(query)
        results.append(res)

        print("\n[Retrieved Vector Chunks]")
        for rc in res["retrieved_chunks"]:
            print(f"  - {rc['chunk_id']} ({rc['source_type']}, cosine_sim={rc['similarity']})")

        print("\n[Executed Python Tool Calls]")
        for tc in res["tool_calls"]:
            print(f"  - Tool: {tc['tool_name']}({tc['arguments']})")
            preview_str = json.dumps(tc["output_preview"], indent=2)
            print(preview_str[:900] + ("\n  ... [truncated]" if len(preview_str) > 900 else ""))

        print("\n[LLM Grounded Audit Answer]")
        print(res["answer"])
        print()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved demo audit transcript to %s", output_path)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Agentic RAG Data Auditor over COCO JSON & Training Metrics"
    )
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations/instances_pcb.json"))
    parser.add_argument("--metrics-json", type=Path, default=Path("logs/training_metrics.json"))
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "openai", "local"],
        help="LLM backend ('auto' selects openai if API key exists, else local Qwen2.5).",
    )
    parser.add_argument("--openai-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--local-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--query", type=str, default=None, help="Single natural language query")
    parser.add_argument("--demo", action="store_true", help="Run the 2-scenario audit demo")
    parser.add_argument(
        "--save-demo-json",
        type=Path,
        default=Path("logs/rag_audit_demo.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    auditor = AgenticDataAuditor(
        coco_json_path=args.coco_json,
        metrics_json_path=args.metrics_json,
        backend=args.backend,
        openai_model=args.openai_model,
        local_model=args.local_model,
    )

    if args.demo:
        run_demo(auditor, output_path=args.save_demo_json)
    elif args.query:
        res = auditor.ask(args.query)
        print(json.dumps(res, indent=2))
    else:
        print("Interactive RAG Data Auditor ready. Type 'exit' to quit.")
        while True:
            user_q = input("\nAudit Query> ").strip()
            if not user_q or user_q.lower() in {"exit", "quit"}:
                break
            res = auditor.ask(user_q)
            print("\n[Tools Called]:", [t["tool_name"] for t in res["tool_calls"]])
            print("\n" + res["answer"])


if __name__ == "__main__":
    main()
