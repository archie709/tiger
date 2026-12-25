import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def load_json(path):
    with path.open("r", encoding="utf-8") as f: return json.load(f)


def validate_users(train, val, test):
    users = set(train)
    for split, sequences in (("val", val), ("test", test)):
        missing = users - set(sequences)
        extra = set(sequences) - users
        if missing or extra: raise ValueError(f"User mismatch in {split}: missing={len(missing)}, extra={len(extra)}")


def infer_sid_length(*splits):
    sid_length = None
    for sequences in splits:
        for user_id, sequence in sequences.items():
            for sid in sequence:
                if not isinstance(sid, list) or not sid: raise ValueError(f"Invalid SID for user {user_id}: {sid}")
                if sid_length is None: sid_length = len(sid)
                if len(sid) != sid_length: raise ValueError(f"Inconsistent SID length for user {user_id}: {sid}")
    if sid_length is None: raise ValueError("No SIDs found")
    return sid_length


def require_single_target(sequence, split, user_id):
    if len(sequence) != 1: raise ValueError(f"Expected one {split} target for user {user_id}, found {len(sequence)}")
    return sequence[0]


def build_samples(train, val, test):
    train_samples = []
    val_samples = []
    test_samples = []
    for user_id, train_sequence in train.items():
        for index in range(1, len(train_sequence)):
            train_samples.append({"user_id": user_id, "history_sids": train_sequence[:index], "target_sid": train_sequence[index]})
        val_target = require_single_target(val[user_id], "validation", user_id)
        test_target = require_single_target(test[user_id], "test", user_id)
        val_samples.append({"user_id": user_id, "history_sids": train_sequence, "target_sid": val_target})
        test_samples.append({"user_id": user_id, "history_sids": train_sequence + val[user_id], "target_sid": test_target})
    return {"train": train_samples, "val": val_samples, "test": test_samples}


def sample_stats(samples):
    lengths = [len(sample["history_sids"]) for sample in samples]
    return {"samples": len(samples), "average_history_length": sum(lengths) / len(lengths) if lengths else 0.0, "max_history_length": max(lengths, default=0)}


def build_generation_data(args):
    train = load_json(args.train_sid)
    val = load_json(args.val_sid)
    test = load_json(args.test_sid)
    validate_users(train, val, test)
    sid_length = infer_sid_length(train, val, test)
    samples = build_samples(train, val, test)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in samples.items():
        with (args.output_dir / f"generation_{split}.json").open("w", encoding="utf-8") as f: json.dump(rows, f, ensure_ascii=False)
    print(json.dumps({"sid_length": sid_length, "splits": {split: sample_stats(rows) for split, rows in samples.items()}}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Build autoregressive TIGER next-item generation examples.")
    parser.add_argument("--train-sid",  type=Path, default=ROOT / "data/processed/tiger/train_sid.json")
    parser.add_argument("--val-sid",    type=Path, default=ROOT / "data/processed/tiger/val_sid.json")
    parser.add_argument("--test-sid",   type=Path, default=ROOT / "data/processed/tiger/test_sid.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/tiger")
    return parser.parse_args()


if __name__ == "__main__":
    build_generation_data(parse_args())
