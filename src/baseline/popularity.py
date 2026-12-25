import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def recommend(train, ranked_items, topk, history_extra=None):
    recommendations = {}
    for user, sequence in train.items():
        history = set(sequence)
        if history_extra: history.update(history_extra[user])
        recommendations[user] = [item for item in ranked_items if item not in history][:topk]
    return recommendations


def run_popularity(train_path, output_path, topk=50, history_extra_path=None, item2id_path=None):
    with train_path.open("r", encoding="utf-8") as f:
        train = json.load(f)
    history_extra = None
    if history_extra_path:
        with history_extra_path.open("r", encoding="utf-8") as f: history_extra = json.load(f)

    item_counts = Counter(item for sequence in train.values() for item in sequence)
    ranked_items = sorted(item_counts, key=lambda item: (-item_counts[item], item))
    if item2id_path:
        with item2id_path.open("r", encoding="utf-8") as f: catalog = sorted(json.load(f).values())
        ranked_items.extend(item for item in catalog if item not in item_counts)
    recommendations = recommend(train, ranked_items, topk, history_extra)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(recommendations, f, ensure_ascii=False, indent=2)

    num_users = len(train)
    stats = {
        "num_users": num_users,
        "num_items": len(ranked_items),
        "topk": topk,
        "avg_candidates_per_user": sum(map(len, recommendations.values())) / num_users if num_users else 0,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Popularity-based recommendation.")
    parser.add_argument("--train",  type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/popularity_topk.json")
    parser.add_argument("--topk",   type=int,  default=50)
    parser.add_argument("--history-extra", type=Path)
    parser.add_argument("--item2id",       type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_popularity(args.train, args.output, args.topk, args.history_extra, args.item2id)
