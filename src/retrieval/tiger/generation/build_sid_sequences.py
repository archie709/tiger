import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def load_json(path):
    with path.open("r", encoding="utf-8") as f: return json.load(f)


def convert_sequences(sequences, item_sids, split, sid_length):
    converted = {}
    item_count = 0
    for user_id, item_ids in sequences.items():
        user_sids = []
        for item_id in item_ids:
            key = str(item_id)
            if key not in item_sids: raise KeyError(f"Missing SID for item {item_id} in {split}, user {user_id}")
            sid = item_sids[key]
            if not isinstance(sid, list) or len(sid) != sid_length: raise ValueError(f"Invalid SID for item {item_id}: {sid}")
            user_sids.append(sid)
        converted[user_id] = user_sids
        item_count += len(item_ids)
    return converted, item_count


def build_sid_sequences(args):
    item_sids = load_json(args.item_sids)
    if not item_sids: raise ValueError("item_sids.json is empty")
    sid_length = len(next(iter(item_sids.values())))
    splits = {"train": args.train, "val": args.val, "test": args.test}
    outputs = {}
    stats = {}
    for split, path in splits.items():
        sequences = load_json(path)
        outputs[split], item_count = convert_sequences(sequences, item_sids, split, sid_length)
        stats[split] = {"users": len(sequences), "converted_items": item_count, "missing_sids": 0}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, sequences in outputs.items():
        with (args.output_dir / f"{split}_sid.json").open("w", encoding="utf-8") as f: json.dump(sequences, f, ensure_ascii=False)
    print(json.dumps({"sid_length": sid_length, "splits": stats}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Replace item IDs with TIGER semantic IDs in sequential splits.")
    parser.add_argument("--train",      type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--val",        type=Path, default=ROOT / "data/processed/val.json")
    parser.add_argument("--test",       type=Path, default=ROOT / "data/processed/test.json")
    parser.add_argument("--item-sids",  type=Path, default=ROOT / "data/processed/tiger/item_sids.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/tiger")
    return parser.parse_args()


if __name__ == "__main__":
    build_sid_sequences(parse_args())
