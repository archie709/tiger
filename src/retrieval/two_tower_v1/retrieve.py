import argparse
import json
from pathlib import Path

import torch

try:
    from .model import TwoTower
except ImportError:
    from model import TwoTower


ROOT = Path(__file__).resolve().parents[3]


def retrieve(train_path, checkpoint_path, output_path, topk=50, batch_size=512, history_extra_path=None):
    with train_path.open("r", encoding="utf-8") as f:
        train = json.load(f)
    if history_extra_path:
        with history_extra_path.open("r", encoding="utf-8") as f: history_extra = json.load(f)
        train = {user: items + history_extra[user] for user, items in train.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = TwoTower(checkpoint["num_users"], checkpoint["num_items"], checkpoint["embedding_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    item_ids = checkpoint["item_ids"]
    item_columns = {item: column for column, item in enumerate(item_ids)}
    item_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)
    users = sorted(train, key=int)
    recommendations = {}

    with torch.no_grad():
        item_vectors = model.encode_items(item_tensor)
        for start in range(0, len(users), batch_size):
            batch_users = users[start:start + batch_size]
            user_tensor = torch.tensor([int(user) for user in batch_users], dtype=torch.long, device=device)
            scores = model.encode_users(user_tensor) @ item_vectors.T

            for row, user in enumerate(batch_users):
                columns = [item_columns[item] for item in train[user] if item in item_columns]
                scores[row, columns] = -torch.inf

            k = min(topk, len(item_ids))
            top_scores, top_columns = torch.topk(scores, k=k, dim=1)
            for row, user in enumerate(batch_users):
                recommendations[user] = [item_ids[column] for score, column in zip(top_scores[row].tolist(), top_columns[row].tolist()) if score != -torch.inf]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(recommendations, f, ensure_ascii=False, indent=2)

    num_users = len(users)
    stats = {
        "num_users": num_users,
        "num_items": len(item_ids),
        "topk": topk,
        "avg_candidates_per_user": sum(map(len, recommendations.values())) / num_users if num_users else 0,
    }
    print(f"device={device}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Brute-force retrieval for the two-tower V1 model.")
    parser.add_argument("--train",      type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/two_tower_v1.pt")
    parser.add_argument("--output",     type=Path, default=ROOT / "data/processed/two_tower_topk.json")
    parser.add_argument("--topk",       type=int,  default=50)
    parser.add_argument("--batch-size", type=int,  default=512)
    parser.add_argument("--history-extra", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    retrieve(args.train, args.checkpoint, args.output, args.topk, args.batch_size, args.history_extra)
