import argparse
import json
from pathlib import Path

import torch

try:
    from .retrieve_ann import build_history_tensors, load_model
except ImportError:
    from retrieve_ann import build_history_tensors, load_model


ROOT = Path(__file__).resolve().parents[3]


def retrieve(args):
    with args.train.open("r", encoding="utf-8") as f: train = json.load(f)
    histories_json = train
    if args.history_extra:
        with args.history_extra.open("r", encoding="utf-8") as f: history_extra = json.load(f)
        histories_json = {user: items + history_extra[user] for user, items in train.items()}
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device)
    item_ids = checkpoint["item_ids"]
    if args.candidate_scope == "train":
        train_items = {item for items in train.values() for item in items}
        item_ids = [item for item in item_ids if item in train_items]
    item_columns = {item: column for column, item in enumerate(item_ids)}
    histories, history_ids, history_mask = build_history_tensors(histories_json, checkpoint["num_users"])
    history_ids = history_ids.to(device)
    history_mask = history_mask.to(device)
    item_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)
    users = sorted(histories)
    recommendations = {}

    with torch.no_grad():
        item_vectors = model.encode_items(item_tensor)
        for start in range(0, len(users), args.batch_size):
            batch_users = users[start:start + args.batch_size]
            user_tensor = torch.tensor(batch_users, dtype=torch.long, device=device)
            scores = model.encode_users(user_tensor, history_ids[user_tensor], history_mask[user_tensor]) @ item_vectors.T
            for row, user in enumerate(batch_users):
                columns = [item_columns[item] for item in histories[user] if item in item_columns]
                scores[row, columns] = -torch.inf
            top_columns = torch.topk(scores, k=min(args.topk, len(item_ids)), dim=1).indices.tolist()
            for user, columns in zip(batch_users, top_columns):
                recommendations[str(user)] = [item_ids[column] for column in columns]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump(recommendations, f, ensure_ascii=False, indent=2)
    num_users = len(users)
    stats = {"num_users": num_users, "num_items": len(item_ids), "topk": args.topk, "avg_candidates_per_user": sum(map(len, recommendations.values())) / num_users if num_users else 0, "model_device": str(device)}
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Exact full-catalog retrieval for Two-Tower V2.")
    parser.add_argument("--train",      type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/two_tower_v2_best.pt")
    parser.add_argument("--output",     type=Path, default=ROOT / "data/processed/two_tower_v2_exact_topk.json")
    parser.add_argument("--topk",       type=int,  default=50)
    parser.add_argument("--batch-size", type=int,  default=512)
    parser.add_argument("--candidate-scope", choices=["checkpoint", "train"], default="checkpoint")
    parser.add_argument("--history-extra", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    retrieve(parse_args())
