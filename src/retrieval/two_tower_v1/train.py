import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from .model import TwoTower
except ImportError:
    from model import TwoTower


ROOT = Path(__file__).resolve().parents[3]
SEED = 42


class InteractionDataset(Dataset):
    def __init__(self, train, num_negatives):
        self.histories = {int(user): set(items) for user, items in train.items()}
        self.samples = [(user, item) for user in sorted(self.histories) for item in sorted(self.histories[user])]
        self.item_ids = sorted({item for items in self.histories.values() for item in items})
        self.num_negatives = num_negatives

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        user, positive_item = self.samples[index]
        negatives = []
        selected = set()
        while len(negatives) < self.num_negatives:
            item = random.choice(self.item_ids)
            if item not in self.histories[user] and item not in selected:
                negatives.append(item)
                selected.add(item)
        return user, torch.tensor([positive_item] + negatives, dtype=torch.long)


def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def evaluate_validation(model, histories, val, item_ids, batch_size, device, topk=50):
    users = sorted(histories.keys() & val.keys())
    item_columns = {item: column for column, item in enumerate(item_ids)}
    item_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)
    hits = 0
    ndcg = 0.0

    model.eval()
    with torch.no_grad():
        item_vectors = model.encode_items(item_tensor)
        for start in range(0, len(users), batch_size):
            batch_users = users[start:start + batch_size]
            user_tensor = torch.tensor(batch_users, dtype=torch.long, device=device)
            scores = model.encode_users(user_tensor) @ item_vectors.T
            for row, user in enumerate(batch_users):
                columns = [item_columns[item] for item in histories[user] if item in item_columns]
                scores[row, columns] = -torch.inf

            top_columns = torch.topk(scores, k=min(topk, len(item_ids)), dim=1).indices.tolist()
            for user, columns in zip(batch_users, top_columns):
                ranked_items = [item_ids[column] for column in columns]
                target = val[user][0]
                if target in ranked_items:
                    rank = ranked_items.index(target) + 1
                    hits += 1
                    ndcg += 1.0 / math.log2(rank + 1)

    return hits / len(users), ndcg / len(users)


def save_checkpoint(model, output_path, num_users, num_items, embedding_dim, item_ids, epoch, recall, ndcg):
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({
        "model_state_dict": state_dict,
        "num_users": num_users,
        "num_items": num_items,
        "embedding_dim": embedding_dim,
        "item_ids": item_ids,
        "best_epoch": epoch,
        "val_recall@50": recall,
        "val_ndcg@50": ndcg,
    }, output_path)


def train_model(train_path, val_path, output_path, epochs, batch_size, lr, embedding_dim, num_negatives):
    set_seed()
    with train_path.open("r", encoding="utf-8") as f:
        train = json.load(f)
    with val_path.open("r", encoding="utf-8") as f:
        val = {int(user): items for user, items in json.load(f).items()}

    dataset = InteractionDataset(train, num_negatives)
    num_users = max(dataset.histories) + 1
    num_items = max(max(dataset.item_ids), max(item for items in val.values() for item in items)) + 1
    item_ids = list(range(num_items))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoTower(num_users, num_items, embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_recall = -1.0
    best_ndcg = -1.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, users={len(dataset.histories)}, items={len(item_ids)}, positive_samples={len(dataset)}")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for user_ids, batch_item_ids in loader:
            user_ids = user_ids.to(device)
            batch_item_ids = batch_item_ids.to(device)
            scores = model(user_ids, batch_item_ids)
            targets = torch.zeros(len(user_ids), dtype=torch.long, device=device)
            loss = criterion(scores, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(user_ids)
        val_recall, val_ndcg = evaluate_validation(model, dataset.histories, val, item_ids, batch_size, device)
        is_best = (val_recall, val_ndcg) > (best_recall, best_ndcg)
        if is_best:
            best_recall, best_ndcg = val_recall, val_ndcg
            save_checkpoint(model, output_path, num_users, num_items, embedding_dim, item_ids, epoch, val_recall, val_ndcg)
        print(f"epoch={epoch}/{epochs}, loss={total_loss / len(dataset):.6f}, val_recall@50={val_recall:.6f}, val_ndcg@50={val_ndcg:.6f}, best={is_best}")

    print(f"best_epoch checkpoint saved to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the ID-only two-tower V1 model.")
    parser.add_argument("--train",         type=Path,  default=ROOT / "data/processed/train.json")
    parser.add_argument("--val",           type=Path,  default=ROOT / "data/processed/val.json")
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--batch-size",    type=int,   default=256)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int,   default=64)
    parser.add_argument("--num-negatives", type=int,   default=20)
    parser.add_argument("--output",        type=Path,  default=ROOT / "checkpoints/two_tower_v1_best.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(args.train, args.val, args.output, args.epochs, args.batch_size, args.lr, args.embedding_dim, args.num_negatives)
