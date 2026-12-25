import argparse
import csv
import json
import random
import re
from collections import defaultdict
from html import unescape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
SEED = 42
CSV_FIELDS = ["group_rank", "sample_tier", "sid", "group_size", "item_id", "asin", "title", "brand", "main_cat", "category", "description_summary"]


def clean_text(value):
    if isinstance(value, list): value = " ".join(str(part) for part in value if part)
    if not isinstance(value, str): return ""
    value = re.sub(r"<[^>]+>", " ", unescape(value))
    return " ".join(value.split())


def summarize(value, max_chars):
    text = clean_text(value)
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def load_collision_groups(sids_path):
    with sids_path.open("r", encoding="utf-8") as f: item_sids = json.load(f)
    grouped = defaultdict(list)
    for item_id, sid in item_sids.items(): grouped[tuple(sid)].append(int(item_id))
    groups = [(sid, sorted(item_ids)) for sid, item_ids in grouped.items() if len(item_ids) > 1]
    return sorted(groups, key=lambda group: (-len(group[1]), group[0]))


def load_metadata(metadata_path, asins):
    records = {}
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            asin = record.get("asin")
            if asin in asins and asin not in records: records[asin] = record
    return records


def build_groups(groups, id2asin, records, description_chars):
    output = []
    for rank, (sid, item_ids) in enumerate(groups, 1):
        items = []
        for item_id in item_ids:
            asin = id2asin.get(item_id, "")
            record = records.get(asin, {})
            category = record.get("category", [])
            category = category if isinstance(category, list) else []
            items.append({"item_id": item_id, "asin": asin, "title": clean_text(record.get("title")), "brand": clean_text(record.get("brand")), "main_cat": clean_text(record.get("main_cat")), "category": [clean_text(value) for value in category if clean_text(value)], "description_summary": summarize(record.get("description"), description_chars)})
        output.append({"group_rank": rank, "sid": list(sid), "group_size": len(items), "items": items})
    return output


def same_value_ratio(groups, field):
    matches = 0
    for group in groups:
        if field == "leaf_category": values = [item["category"][-1] if item["category"] else "" for item in group["items"]]
        else: values = [item[field].strip().lower() for item in group["items"]]
        matches += len(set(values)) == 1
    return matches / len(groups) if groups else 0.0


def build_stats(groups):
    collision_items = sum(group["group_size"] for group in groups)
    return {"collision_group_count": len(groups), "collision_item_count": collision_items, "collision_excess_count": collision_items - len(groups), "max_collision_group_size": max((group["group_size"] for group in groups), default=0), "average_group_size": collision_items / len(groups) if groups else 0.0, "same_brand_group_ratio": same_value_ratio(groups, "brand"), "same_main_cat_group_ratio": same_value_ratio(groups, "main_cat"), "same_leaf_category_group_ratio": same_value_ratio(groups, "leaf_category")}


def flatten_groups(groups, tiers=None):
    rows = []
    tiers = tiers or {}
    for group in groups:
        for item in group["items"]:
            rows.append({"group_rank": group["group_rank"], "sample_tier": tiers.get(group["group_rank"], ""), "sid": "-".join(map(str, group["sid"])), "group_size": group["group_size"], "item_id": item["item_id"], "asin": item["asin"], "title": item["title"], "brand": item["brand"], "main_cat": item["main_cat"], "category": " > ".join(item["category"]), "description_summary": item["description_summary"]})
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def sample_groups(groups, count=30):
    rng = random.Random(SEED)
    tiers = {"large": [group for group in groups if group["group_size"] >= 4], "medium": [group for group in groups if group["group_size"] == 3], "small": [group for group in groups if group["group_size"] == 2]}
    selected = []
    labels = {}
    for label, candidates in tiers.items():
        picked = rng.sample(candidates, min(10, len(candidates)))
        selected.extend(picked)
        labels.update({group["group_rank"]: label for group in picked})
    remaining = [group for group in groups if group["group_rank"] not in labels]
    for group in rng.sample(remaining, min(count - len(selected), len(remaining))):
        selected.append(group)
        labels[group["group_rank"]] = "large" if group["group_size"] >= 4 else "medium" if group["group_size"] == 3 else "small"
    return sorted(selected, key=lambda group: (-group["group_size"], group["group_rank"])), labels


def analyze(args):
    with args.item2id.open("r", encoding="utf-8") as f: item2id = json.load(f)
    id2asin = {item_id: asin for asin, item_id in item2id.items()}
    raw_groups = load_collision_groups(args.sids)
    collision_ids = {item_id for _, item_ids in raw_groups for item_id in item_ids}
    collision_asins = {id2asin[item_id] for item_id in collision_ids if item_id in id2asin}
    records = load_metadata(args.metadata, collision_asins)
    groups = build_groups(raw_groups, id2asin, records, args.description_chars)
    stats = build_stats(groups)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump({"statistics": stats, "collision_groups": groups}, f, indent=2, ensure_ascii=False)
    write_csv(args.csv, flatten_groups(groups))
    sampled, labels = sample_groups(groups, args.sample_groups)
    write_csv(args.samples, flatten_groups(sampled, labels))
    print(json.dumps({**stats, "sampled_groups": len(sampled), "json": str(args.output), "csv": str(args.csv), "samples": str(args.samples)}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze semantic similarity within TIGER SID collision groups.")
    parser.add_argument("--sids",              type=Path, default=ROOT / "data/processed/tiger/item_sids.json")
    parser.add_argument("--item2id",           type=Path, default=ROOT / "data/processed/item2id.json")
    parser.add_argument("--metadata",          type=Path, default=ROOT / "data/raw/meta_Industrial_and_Scientific.json")
    parser.add_argument("--output",            type=Path, default=ROOT / "outputs/results/tiger_sid_collisions.json")
    parser.add_argument("--csv",               type=Path, default=ROOT / "outputs/results/tiger_sid_collisions.csv")
    parser.add_argument("--samples",           type=Path, default=ROOT / "outputs/results/tiger_sid_collision_samples.csv")
    parser.add_argument("--description-chars", type=int,  default=240)
    parser.add_argument("--sample-groups",     type=int,  default=30)
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
