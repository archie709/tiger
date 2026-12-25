import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import torch

try:
    from .model import TwoTowerV2
except ImportError:
    from model import TwoTowerV2


ROOT = Path(__file__).resolve().parents[3]


def build_history_tensors(train, num_users):
    histories = {int(user): set(items) for user, items in train.items()}
    max_length = max(map(len, histories.values()))
    history_ids = torch.zeros((num_users, max_length), dtype=torch.long)
    history_mask = torch.zeros((num_users, max_length), dtype=torch.float32)
    for user, items in histories.items():
        items = sorted(items)
        history_ids[user, :len(items)] = torch.tensor(items)
        history_mask[user, :len(items)] = 1.0
    return histories, history_ids, history_mask


def load_model(checkpoint, device):
    model = TwoTowerV2(checkpoint["num_users"], checkpoint["num_items"], checkpoint["num_categories"], checkpoint["num_brands"], checkpoint["title_vocab_size"], checkpoint["embedding_dim"], checkpoint["temperature"], checkpoint["item_category_ids"], checkpoint["item_brand_ids"], checkpoint["item_title_ids"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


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
    histories, history_ids, history_mask = build_history_tensors(histories_json, checkpoint["num_users"])
    history_ids = history_ids.to(device)
    history_mask = history_mask.to(device)

    item_batches = []
    with torch.no_grad():
        for start in range(0, len(item_ids), args.batch_size):
            batch = torch.tensor(item_ids[start:start + args.batch_size], dtype=torch.long, device=device)
            item_batches.append(model.encode_items(batch).cpu())
    item_vectors = np.ascontiguousarray(torch.cat(item_batches).numpy().astype("float32"))

    nlist = max(1, int(len(item_ids) ** 0.5))
    quantizer = faiss.IndexFlatIP(checkpoint["embedding_dim"])
    cpu_index = faiss.IndexIVFFlat(quantizer, checkpoint["embedding_dim"], nlist, faiss.METRIC_INNER_PRODUCT)
    cpu_index.nprobe = min(args.nprobe, nlist)
    index = cpu_index
    faiss_device = "cpu"
    if torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
        resources = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(resources, 0, cpu_index)
        faiss_device = "gpu"
    index.train(item_vectors)
    index.add(item_vectors)

    users = sorted(histories)
    search_k = min(args.search_k or args.topk + 100, len(item_ids))
    recommendations = {}
    with torch.no_grad():
        for start in range(0, len(users), args.batch_size):
            batch_users = users[start:start + args.batch_size]
            user_tensor = torch.tensor(batch_users, dtype=torch.long, device=device)
            user_vectors = model.encode_users(user_tensor, history_ids[user_tensor], history_mask[user_tensor]).cpu().numpy().astype("float32")
            _, neighbors = index.search(np.ascontiguousarray(user_vectors), search_k)
            for user, columns in zip(batch_users, neighbors):
                seen = histories[user]
                ranked = []
                selected = set()
                for column in columns:
                    item = item_ids[column]
                    if item not in seen and item not in selected:
                        ranked.append(item)
                        selected.add(item)
                    if len(ranked) == args.topk: break
                recommendations[str(user)] = ranked

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump(recommendations, f, ensure_ascii=False, indent=2)
    num_users = len(users)
    stats = {"num_users": num_users, "num_items": len(item_ids), "topk": args.topk, "search_k": search_k, "nlist": nlist, "nprobe": cpu_index.nprobe, "avg_candidates_per_user": sum(map(len, recommendations.values())) / num_users if num_users else 0, "model_device": str(device), "faiss_device": faiss_device}
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="FAISS ANN retrieval for Two-Tower V2.")
    parser.add_argument("--train",      type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/two_tower_v2_best.pt")
    parser.add_argument("--output",     type=Path, default=ROOT / "data/processed/two_tower_v2_ann_topk.json")
    parser.add_argument("--topk",       type=int,  default=50)
    parser.add_argument("--search-k",   type=int)
    parser.add_argument("--nprobe",     type=int,  default=10)
    parser.add_argument("--batch-size", type=int,  default=512)
    parser.add_argument("--history-extra", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    retrieve(parse_args())
