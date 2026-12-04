"""Phase 3: agentic RAG auditor for the COCO dataset + training metrics.

Flow
----
1. Ingest: chunk the COCO JSON and metrics.jsonl, embed with sentence-transformers,
   store in a persistent ChromaDB collection.
2. Query: retrieve the top-k chunks for the question and hand them to the LLM as
   grounding context.
3. Tools: the LLM may call Python tools that compute exact numbers straight from
   the JSON (areas, class balance, ...). Retrieval gives context; tools give math.

Usage
-----
    export ANTHROPIC_API_KEY=...
    python llm_auditor.py --coco data/annotations.json --metrics outputs/metrics.jsonl --demo
    python llm_auditor.py --coco data/annotations.json --metrics outputs/metrics.jsonl --query "..."
    python llm_auditor.py --coco data/annotations.json --metrics outputs/metrics.jsonl --tools-only
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION = "dataset_audit"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_coco(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def load_metrics(path: Optional[Path]) -> List[dict]:
    if path is None or not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# --------------------------------------------------------------------------- #
# Tools (pure functions over the data -- unit-testable without an LLM)
# --------------------------------------------------------------------------- #
def _index(coco: dict):
    images = {i["id"]: i for i in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    return images, cats


def tool_find_small_boxes(coco: dict, max_relative_area: float = 0.001,
                          min_side_px: float = 8.0, limit: int = 20) -> dict:
    """Flag boxes whose area is < max_relative_area of the image, or whose short side < min_side_px."""
    images, cats = _index(coco)
    flagged = []
    for a in coco["annotations"]:
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        img_area = max(im["width"] * im["height"], 1)
        rel = (w * h) / img_area
        if rel < max_relative_area or min(w, h) < min_side_px:
            flagged.append({"annotation_id": a["id"], "file_name": im["file_name"],
                            "category": cats.get(a["category_id"], "?"), "bbox": a["bbox"],
                            "relative_area": round(rel, 6), "score": a.get("score")})
    flagged.sort(key=lambda r: r["relative_area"])
    total = len(coco["annotations"])
    return {"total_annotations": total, "flagged_count": len(flagged),
            "flagged_fraction": round(len(flagged) / total, 4) if total else 0.0,
            "thresholds": {"max_relative_area": max_relative_area, "min_side_px": min_side_px},
            "smallest": flagged[:limit]}


def tool_class_balance(coco: dict, imbalance_threshold: float = 3.0) -> dict:
    """Per-class counts/shares and the max/min imbalance ratio."""
    images, cats = _index(coco)
    counts = Counter(a["category_id"] for a in coco["annotations"])
    total = sum(counts.values())
    per_class = {name: {"count": counts.get(cid, 0),
                        "share": round(counts.get(cid, 0) / total, 4) if total else 0.0}
                 for cid, name in cats.items()}
    nonzero = [v["count"] for v in per_class.values() if v["count"] > 0]
    empty = [n for n, v in per_class.items() if v["count"] == 0]
    ratio = round(max(nonzero) / min(nonzero), 2) if nonzero else None
    with_ann = {a["image_id"] for a in coco["annotations"]}
    return {"total_annotations": total, "per_class": per_class, "classes_with_no_annotations": empty,
            "imbalance_ratio_max_over_min": ratio, "imbalance_threshold": imbalance_threshold,
            "is_imbalanced": bool(empty) or (ratio is not None and ratio > imbalance_threshold),
            "images_total": len(images), "images_without_annotations": len(images) - len(with_ann)}


def tool_bbox_statistics(coco: dict, category: Optional[str] = None) -> dict:
    """Distribution of box area (relative to image), aspect ratio and boxes-per-image."""
    images, cats = _index(coco)
    rel, aspect = [], []
    per_image = Counter()
    for a in coco["annotations"]:
        if category and cats.get(a["category_id"], "").lower() != category.lower():
            continue
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        rel.append(w * h / max(im["width"] * im["height"], 1))
        aspect.append(w / max(h, 1e-9))
        per_image[a["image_id"]] += 1
    if not rel:
        return {"category": category, "count": 0}

    def summary(v):
        v = np.asarray(v)
        return {"min": float(v.min()), "p5": float(np.percentile(v, 5)), "median": float(np.median(v)),
                "mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    return {"category": category or "all", "count": len(rel),
            "relative_area": {k: round(x, 5) for k, x in summary(rel).items()},
            "aspect_ratio_w_over_h": {k: round(x, 3) for k, x in summary(aspect).items()},
            "boxes_per_image": {"mean": round(float(np.mean(list(per_image.values()))), 2),
                                "max": max(per_image.values())}}


def tool_training_diagnostics(metrics: List[dict], overfit_patience: int = 3) -> dict:
    """Summarise the run and flag a train/val divergence."""
    if not metrics:
        return {"error": "no training metrics were loaded"}
    val = [m["val_loss"] for m in metrics]
    train = [m["train_loss"] for m in metrics]
    best_i = int(np.argmin(val))
    since_best = len(metrics) - 1 - best_i
    rising_val = since_best >= overfit_patience and val[-1] > val[best_i]
    train_still_falling = len(train) > best_i + 1 and train[-1] < train[best_i]
    map_vals = [m.get("val_map50", 0.0) for m in metrics]
    return {"epochs_run": len(metrics), "best_epoch": metrics[best_i]["epoch"],
            "best_val_loss": round(val[best_i], 4), "final_train_loss": round(train[-1], 4),
            "final_val_loss": round(val[-1], 4), "final_gap_val_minus_train": round(val[-1] - train[-1], 4),
            "epochs_since_best": since_best, "best_val_map50": round(max(map_vals), 4),
            "final_val_map50": round(map_vals[-1], 4),
            "overfitting_suspected": bool(train_still_falling and since_best >= overfit_patience),
            "val_loss_rising_since_best": bool(rising_val)}


TOOL_SCHEMAS = [
    {"name": "find_small_boxes",
     "description": "Scan every annotation and list suspiciously small bounding boxes (tiny relative "
                    "area or very short side). Use for questions about annotation quality or label noise.",
     "input_schema": {"type": "object", "properties": {
         "max_relative_area": {"type": "number", "description": "Flag boxes with area below this fraction of the image (default 0.001)."},
         "min_side_px": {"type": "number", "description": "Flag boxes whose shorter side is below this many pixels (default 8)."},
         "limit": {"type": "integer", "description": "Max flagged boxes to return (default 20)."}}}},
    {"name": "class_balance",
     "description": "Compute per-class annotation counts, shares and the max/min imbalance ratio.",
     "input_schema": {"type": "object", "properties": {
         "imbalance_threshold": {"type": "number", "description": "Ratio above which the dataset is called imbalanced (default 3)."}}}},
    {"name": "bbox_statistics",
     "description": "Distribution statistics (relative area, aspect ratio, boxes per image), optionally for one category.",
     "input_schema": {"type": "object", "properties": {
         "category": {"type": "string", "description": "Category name; omit for all classes."}}}},
    {"name": "training_diagnostics",
     "description": "Summarise the training run from the metrics log: best epoch, final losses, mAP, and an overfitting check.",
     "input_schema": {"type": "object", "properties": {}}},
]


def make_tool_registry(coco: dict, metrics: List[dict]) -> Dict[str, Callable[..., dict]]:
    return {
        "find_small_boxes": lambda **kw: tool_find_small_boxes(coco, **kw),
        "class_balance": lambda **kw: tool_class_balance(coco, **kw),
        "bbox_statistics": lambda **kw: tool_bbox_statistics(coco, **kw),
        "training_diagnostics": lambda **kw: tool_training_diagnostics(metrics),
    }


# --------------------------------------------------------------------------- #
# Chunking + vector store
# --------------------------------------------------------------------------- #
def build_chunks(coco: dict, metrics: List[dict]) -> List[dict]:
    """Return [{'id', 'text', 'meta'}]: global, per-category, per-image, per-epoch and run summary."""
    images, cats = _index(coco)
    chunks: List[dict] = []
    by_image: Dict[int, List[dict]] = {i: [] for i in images}
    for a in coco["annotations"]:
        by_image[a["image_id"]].append(a)

    balance = tool_class_balance(coco)
    chunks.append({"id": "global", "meta": {"kind": "global"}, "text": (
        f"Dataset overview: {len(images)} images, {len(coco['annotations'])} annotations, "
        f"{len(cats)} categories ({', '.join(cats.values())}). Per-class counts: "
        f"{json.dumps(balance['per_class'])}. Imbalance ratio (max/min): "
        f"{balance['imbalance_ratio_max_over_min']}. Images without annotations: "
        f"{balance['images_without_annotations']}.")})

    for cid, name in cats.items():
        stats = tool_bbox_statistics(coco, name)
        if stats["count"] == 0:
            text = f"Category '{name}' has zero annotations."
        else:
            n_img = len({a["image_id"] for a in coco["annotations"] if a["category_id"] == cid})
            text = (f"Category '{name}': {stats['count']} boxes across {n_img} images. Relative box area "
                    f"(box/image): {json.dumps(stats['relative_area'])}. Aspect ratio w/h: "
                    f"{json.dumps(stats['aspect_ratio_w_over_h'])}.")
        chunks.append({"id": f"category_{cid}", "meta": {"kind": "category"}, "text": text})

    for iid, im in images.items():
        anns = by_image[iid]
        parts = []
        for a in anns[:25]:
            x, y, w, h = a["bbox"]
            rel = w * h / max(im["width"] * im["height"], 1)
            parts.append(f"{cats.get(a['category_id'], '?')} bbox=[{x:.0f},{y:.0f},{w:.0f},{h:.0f}] "
                         f"rel_area={rel:.4f} score={a.get('score', 'n/a')}")
        chunks.append({"id": f"image_{iid}", "meta": {"kind": "image"}, "text": (
            f"Image {iid} ({im['file_name']}, {im['width']}x{im['height']}) has {len(anns)} annotations"
            + (": " + "; ".join(parts) if parts else " (no objects detected)."))})

    for m in metrics:
        chunks.append({"id": f"epoch_{m['epoch']}", "meta": {"kind": "metrics"}, "text": (
            f"Epoch {m['epoch']}: train_loss={m['train_loss']:.4f} val_loss={m['val_loss']:.4f} "
            f"val_map50={m.get('val_map50', 0):.4f} lr={m['lr']:.2e}")})
    if metrics:
        chunks.append({"id": "run_summary", "meta": {"kind": "metrics"},
                       "text": "Training run summary: " + json.dumps(tool_training_diagnostics(metrics))})
    return chunks


class VectorStore:
    def __init__(self, db_dir: Path):
        import chromadb
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=str(db_dir))
        self.collection = None

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def ingest(self, chunks: List[dict]) -> None:
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass  # first run
        self.collection = self.client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(chunks), 128):
            batch = chunks[i:i + 128]
            self.collection.add(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                                embeddings=self._embed([c["text"] for c in batch]),
                                metadatas=[c["meta"] for c in batch])

    def retrieve(self, query: str, k: int = 8) -> List[dict]:
        res = self.collection.query(query_embeddings=self._embed([query]), n_results=k)
        return [{"id": i, "text": t, "kind": m["kind"], "distance": round(d, 4)}
                for i, t, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


# --------------------------------------------------------------------------- #
# Agent loop (Anthropic tool use)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You audit an object-detection dataset (COCO JSON) and its training run. "
    "Ground every claim in the retrieved context or in tool results. Retrieved chunks are samples and "
    "summaries, not the full data, so for any count, area or comparison across the dataset call a tool "
    "instead of estimating. If neither the context nor a tool supports a statement, say so. "
    "Note that labels are zero-shot pseudo-labels, not human ground truth. Be concise and give concrete "
    "next steps (which images to re-check, what to change)."
)


def answer_question(client, model: str, question: str, store: VectorStore,
                    tools: Dict[str, Callable[..., dict]], max_steps: int = 6, k: int = 8) -> dict:
    """Retrieve, then let the model call tools until it produces a final answer."""
    retrieved = store.retrieve(question, k=k)
    context = "\n".join(f"[{r['id']}] {r['text']}" for r in retrieved)
    messages: List[dict] = [{"role": "user", "content":
                             f"<retrieved_context>\n{context}\n</retrieved_context>\n\nQuestion: {question}"}]
    tool_log: List[dict] = []
    for _ in range(max_steps):
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM_PROMPT,
                                      tools=TOOL_SCHEMAS, messages=messages)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return {"question": question, "answer": text, "retrieved": retrieved, "tool_calls": tool_log}
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            try:
                output = tools[block.name](**block.input)
                payload, is_error = json.dumps(output, default=str), False
            except Exception as exc:  # report tool failures to the model instead of crashing
                output, payload, is_error = {"error": str(exc)}, json.dumps({"error": str(exc)}), True
            tool_log.append({"name": block.name, "input": block.input, "output": output})
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": payload,
                            "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return {"question": question, "answer": "(stopped: tool-call limit reached)",
            "retrieved": retrieved, "tool_calls": tool_log}


DEMO_QUERIES = [
    "Are there any suspiciously small bounding boxes in the dataset? Which images should I re-check?",
    "Is the dataset class-imbalanced, and what would you do about it?",
    "Based on the training metrics, did the model overfit? When was the best checkpoint?",
]


def format_report_entry(r: dict) -> str:
    lines = [f"## Q: {r['question']}", "", "**Retrieved chunks:** " + ", ".join(c["id"] for c in r["retrieved"]), ""]
    for t in r["tool_calls"]:
        out = json.dumps(t["output"], default=str)
        lines += [f"**Tool call:** `{t['name']}({json.dumps(t['input'])})`", "```json",
                  out if len(out) < 1500 else out[:1500] + " ...", "```", ""]
    lines += ["**Answer:**", "", r["answer"], ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", type=Path, default=Path("data/annotations.json"))
    ap.add_argument("--metrics", type=Path, default=Path("outputs/metrics.jsonl"))
    ap.add_argument("--db-dir", type=Path, default=Path("auditor_db"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--query", help="ask one question")
    ap.add_argument("--demo", action="store_true", help="run the demo queries and write a report")
    ap.add_argument("--report", type=Path, default=Path("outputs/audit_demo.md"))
    ap.add_argument("--tools-only", action="store_true", help="run every tool once, no LLM or API key needed")
    args = ap.parse_args()

    coco, metrics = load_coco(args.coco), load_metrics(args.metrics)
    tools = make_tool_registry(coco, metrics)

    if args.tools_only:
        for name in tools:
            print(f"== {name} ==")
            print(json.dumps(tools[name](), indent=2, default=str)[:3000])
        return

    import anthropic
    store = VectorStore(args.db_dir)
    chunks = build_chunks(coco, metrics)
    store.ingest(chunks)
    print(f"ingested {len(chunks)} chunks into {args.db_dir}")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    if args.demo:
        entries = []
        for q in DEMO_QUERIES:
            r = answer_question(client, args.model, q, store, tools)
            print(f"\nQ: {q}\n  tools used: {[t['name'] for t in r['tool_calls']]}\n\n{r['answer']}")
            entries.append(format_report_entry(r))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("# Auditor demo run\n\n" + "\n".join(entries))
        print(f"\nreport written to {args.report}")
    elif args.query:
        r = answer_question(client, args.model, args.query, store, tools)
        print(format_report_entry(r))
    else:
        print("Interactive mode. Empty line to quit.")
        while True:
            q = input("\nquestion> ").strip()
            if not q:
                break
            print(answer_question(client, args.model, q, store, tools)["answer"])


if __name__ == "__main__":
    main()
