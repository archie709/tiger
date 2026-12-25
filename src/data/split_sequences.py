import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def split_sequences(input_path, output_dir):
    with input_path.open("r", encoding="utf-8") as f:
        sequences = json.load(f)

    train = {user: items[:-2] for user, items in sequences.items()}
    val = {user: [items[-2]] for user, items in sequences.items()}
    test = {user: [items[-1]] for user, items in sequences.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "train.json", train)
    write_json(output_dir / "val.json", val)
    write_json(output_dir / "test.json", test)

    stats = {
        "num_users": len(sequences),
        "num_train_interactions": sum(map(len, train.values())),
        "num_val_interactions": sum(map(len, val.values())),
        "num_test_interactions": sum(map(len, test.values())),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Leave-one-out split for user sequences.")
    parser.add_argument("--input",      type=Path, default=ROOT / "data/processed/user_sequences.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_sequences(args.input, args.output_dir)
