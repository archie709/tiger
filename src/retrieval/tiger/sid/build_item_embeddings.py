import argparse
import json
import re
from html import unescape
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(value):
    if isinstance(value, list): value = " ".join(str(part) for part in value if part)
    if not isinstance(value, str): return ""
    value = re.sub(r"<[^>]+>", " ", unescape(value))
    return " ".join(value.split())


def build_text(record):
    fields = []
    values = [
        ("Title", record.get("title")),
        ("Brand", record.get("brand")),
        ("Category", " > ".join(record.get("category", []))),
        ("Main category", record.get("main_cat")),
        ("Description", record.get("description")),
        ("Features", record.get("feature")),
    ]
    for label, value in values:
        value = clean_text(value)
        if value: fields.append(f"{label}: {value}")
    return " ".join(fields)


def load_item_texts(metadata_path, item2id_path):
    with item2id_path.open("r", encoding="utf-8") as f: item2id = json.load(f)
    item_ids = sorted(item2id.values())
    records = {}
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            asin = record.get("asin")
            if asin in item2id and asin not in records: records[asin] = record
    id2asin = {item_id: asin for asin, item_id in item2id.items()}
    missing = [item_id for item_id in item_ids if id2asin[item_id] not in records]
    if missing: raise ValueError(f"Missing metadata for {len(missing)} items")
    texts = [build_text(records[id2asin[item_id]]) for item_id in item_ids]
    return item_ids, texts


def build_embeddings(args):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError("Install sentence-transformers to build item embeddings") from error

    item_ids, texts = load_item_texts(args.metadata, args.item2id)
    model = SentenceTransformer(args.model, device=args.device)
    embeddings = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    if embeddings.shape[1] != 384: raise ValueError(f"Expected 384-dimensional embeddings, got {embeddings.shape[1]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.item_ids.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings)
    with args.item_ids.open("w", encoding="utf-8") as f: json.dump(item_ids, f)
    norms = np.linalg.norm(embeddings, axis=1)
    print(json.dumps({"items": len(item_ids), "embedding_dim": embeddings.shape[1], "mean_l2_norm": float(norms.mean()), "embeddings": str(args.output), "item_ids": str(args.item_ids)}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Build text-only semantic item embeddings for TIGER V1.")
    parser.add_argument("--metadata",   type=Path, default=ROOT / "data/raw/meta_Industrial_and_Scientific.json")
    parser.add_argument("--item2id",    type=Path, default=ROOT / "data/processed/item2id.json")
    parser.add_argument("--model",      type=str,  default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int,  default=128)
    parser.add_argument("--device",     type=str,  default=None)
    parser.add_argument("--output",     type=Path, default=ROOT / "data/processed/tiger/item_semantic_embeddings.npy")
    parser.add_argument("--item-ids",   type=Path, default=ROOT / "data/processed/tiger/item_ids.json")
    return parser.parse_args()


if __name__ == "__main__":
    build_embeddings(parse_args())
