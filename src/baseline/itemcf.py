import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def build_similarity(train):
    item_freq = Counter()
    cooccur = defaultdict(Counter)

    for sequence in train.values():
        items = set(sequence)
        item_freq.update(items)
        for item in items:
            for other in items:
                if item != other:
                    cooccur[item][other] += 1

    similarity = {}
    for item, neighbors in cooccur.items():
        similarity[item] = {other: count / math.sqrt(item_freq[item] * item_freq[other]) for other, count in neighbors.items()}
    return similarity, item_freq


def recommend(train, similarity, topk, history_extra=None, catalog=None):
    recommendations = {}
    for user, sequence in train.items():
        history = set(sequence)
        if history_extra: history.update(history_extra[user])
        scores = defaultdict(float)
        for item in history:
            for candidate, similarity_score in similarity.get(item, {}).items():
                if candidate not in history:
                    scores[candidate] += similarity_score
        ranked = sorted(scores, key=lambda item: (-scores[item], item))
        if catalog and len(ranked) < topk:
            ranked.extend(item for item in catalog if item not in history and item not in scores)
        recommendations[user] = ranked[:topk]
    return recommendations


def run_itemcf(train_path, output_path, topk=50, history_extra_path=None, item2id_path=None):
    with train_path.open("r", encoding="utf-8") as f:
        train = json.load(f)
    history_extra = None
    catalog = None
    if history_extra_path:
        with history_extra_path.open("r", encoding="utf-8") as f: history_extra = json.load(f)
    if item2id_path:
        with item2id_path.open("r", encoding="utf-8") as f: catalog = sorted(json.load(f).values())

    similarity, item_freq = build_similarity(train)
    recommendations = recommend(train, similarity, topk, history_extra, catalog)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(recommendations, f, ensure_ascii=False, indent=2)

    num_users = len(train)
    stats = {
        "num_users": num_users,
        "num_items": len(catalog) if catalog else len(item_freq),
        "avg_candidates_per_user": sum(map(len, recommendations.values())) / num_users if num_users else 0,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="ItemCF recommendation with cosine similarity.")
    parser.add_argument("--train",  type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/itemcf_topk.json")
    parser.add_argument("--topk",   type=int,  default=50)
    parser.add_argument("--history-extra", type=Path)
    parser.add_argument("--item2id",       type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_itemcf(args.train, args.output, args.topk, args.history_extra, args.item2id)
