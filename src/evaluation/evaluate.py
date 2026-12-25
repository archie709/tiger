import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def evaluate(predictions_path, test_path, output_path, ks):
    with predictions_path.open("r", encoding="utf-8") as f:
        predictions = json.load(f)
    with test_path.open("r", encoding="utf-8") as f:
        test = json.load(f)

    users = predictions.keys() & test.keys()
    recalls = {k: 0.0 for k in ks}
    ndcgs = {k: 0.0 for k in ks}

    for user in users:
        test_item = test[user][0]
        ranked_items = predictions[user]
        rank = ranked_items.index(test_item) + 1 if test_item in ranked_items else None
        for k in ks:
            if rank is not None and rank <= k:
                recalls[k] += 1.0
                ndcgs[k] += 1.0 / math.log2(rank + 1)

    num_users = len(users)
    results = {"num_users": num_users}
    for k in ks:
        results[f"Recall@{k}"] = recalls[k] / num_users if num_users else 0.0
        results[f"NDCG@{k}"] = ndcgs[k] / num_users if num_users else 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ranked recommendations.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--test",        type=Path, default=ROOT / "data/processed/test.json")
    parser.add_argument("--output",      type=Path, required=True)
    parser.add_argument("--ks",          type=int, nargs="+", default=[10, 20, 50])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.predictions, args.test, args.output, args.ks)
