import argparse
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from .model import TwoTowerV2
except ImportError:
    from model import TwoTowerV2


ROOT = Path(__file__).resolve().parents[3]
SEED = 42
MAX_TITLE_TOKENS = 32
MISSING = "<missing>"


class InteractionDataset(Dataset):
    def __init__(self, train, item_ids, num_negatives):
        self.histories = {int(user): set(items) for user, items in train.items()}
        self.samples = [(user, item) for user in sorted(self.histories) for item in sorted(self.histories[user])]
        self.item_ids = item_ids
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


def tokenize(title):
    return re.findall(r"[a-z0-9]+", title.lower())[:MAX_TITLE_TOKENS] or [MISSING]


def load_item_features(metadata_path, item2id_path):
    with item2id_path.open("r", encoding="utf-8") as f:
        item2id = json.load(f)

    num_items = max(item2id.values()) + 1
    records = [None] * num_items
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            item_id = item2id.get(record["asin"])
            if item_id is not None and records[item_id] is None:
                records[item_id] = record

    categories = []
    brands = []
    titles = []
    for record in records:
        category = record.get("category", []) if record else []
        brand = record.get("brand", "") if record else ""
        title = record.get("title", "") if record else ""
        categories.append(category[-1].strip().lower() if category else MISSING)
        brands.append(brand.strip().lower() or MISSING)
        titles.append(tokenize(title))

    category_vocab = {MISSING: 0}
    brand_vocab = {MISSING: 0}
    title_vocab = {"<pad>": 0, MISSING: 1}
    for value in sorted(set(categories) - {MISSING}): category_vocab[value] = len(category_vocab)
    for value in sorted(set(brands) - {MISSING}): brand_vocab[value] = len(brand_vocab)
    for token in sorted({token for title in titles for token in title} - {MISSING}): title_vocab[token] = len(title_vocab)

    category_ids = torch.tensor([category_vocab[value] for value in categories], dtype=torch.long)
    brand_ids = torch.tensor([brand_vocab[value] for value in brands], dtype=torch.long)
    title_ids = torch.zeros((num_items, MAX_TITLE_TOKENS), dtype=torch.long)
    for item_id, title in enumerate(titles):
        token_ids = [title_vocab[token] for token in title]
        title_ids[item_id, :len(token_ids)] = torch.tensor(token_ids)
    return list(range(num_items)), category_ids, brand_ids, title_ids, len(category_vocab), len(brand_vocab), len(title_vocab)


def build_history_tensors(histories, num_users):
    max_length = max(map(len, histories.values()))
    history_ids = torch.zeros((num_users, max_length), dtype=torch.long)
    history_mask = torch.zeros((num_users, max_length), dtype=torch.float32)
    for user, items in histories.items():
        items = sorted(items)
        history_ids[user, :len(items)] = torch.tensor(items)
        history_mask[user, :len(items)] = 1.0
    return history_ids, history_mask


def evaluate_validation(model, histories, history_ids, history_mask, val, item_ids, batch_size, device, topk=50):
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
            scores = model.encode_users(user_tensor, history_ids[user_tensor], history_mask[user_tensor]) @ item_vectors.T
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


def save_checkpoint(model, output_path, config, features, item_ids, epoch, recall, ndcg):
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"model_state_dict": state_dict, **config, **features, "item_ids": item_ids, "best_epoch": epoch, "val_recall@50": recall, "val_ndcg@50": ndcg}, output_path)


def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def train_model(args):
    set_seed()
    with args.train.open("r", encoding="utf-8") as f: train = json.load(f)
    with args.val.open("r", encoding="utf-8") as f: val = {int(user): items for user, items in json.load(f).items()}

    item_ids, category_ids, brand_ids, title_ids, num_categories, num_brands, title_vocab_size = load_item_features(args.metadata, args.item2id)
    dataset = InteractionDataset(train, item_ids, args.num_negatives)
    num_users = max(dataset.histories) + 1
    history_ids, history_mask = build_history_tensors(dataset.histories, num_users)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoTowerV2(num_users, len(item_ids), num_categories, num_brands, title_vocab_size, args.embedding_dim, args.temperature, category_ids, brand_ids, title_ids).to(device)
    history_ids = history_ids.to(device)
    history_mask = history_mask.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_recall = -1.0
    best_ndcg = -1.0
    config = {"num_users": num_users, "num_items": len(item_ids), "num_categories": num_categories, "num_brands": num_brands, "title_vocab_size": title_vocab_size, "embedding_dim": args.embedding_dim, "temperature": args.temperature}
    features = {"item_category_ids": category_ids, "item_brand_ids": brand_ids, "item_title_ids": title_ids}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, users={num_users}, items={len(item_ids)}, categories={num_categories}, brands={num_brands}, title_tokens={title_vocab_size}, positive_samples={len(dataset)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for user_ids, candidate_ids in loader:
            user_ids = user_ids.to(device)
            candidate_ids = candidate_ids.to(device)
            logits = model(user_ids, history_ids[user_ids], history_mask[user_ids], candidate_ids)
            targets = torch.zeros(len(user_ids), dtype=torch.long, device=device)
            loss = criterion(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(user_ids)

        val_recall, val_ndcg = evaluate_validation(model, dataset.histories, history_ids, history_mask, val, item_ids, args.batch_size, device)
        is_best = (val_recall, val_ndcg) > (best_recall, best_ndcg)
        if is_best:
            best_recall, best_ndcg = val_recall, val_ndcg
            save_checkpoint(model, args.output, config, features, item_ids, epoch, val_recall, val_ndcg)
        print(f"epoch={epoch}/{args.epochs}, loss={total_loss / len(dataset):.6f}, val_recall@50={val_recall:.6f}, val_ndcg@50={val_ndcg:.6f}, best={is_best}")
    print(f"best checkpoint saved to {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Two-Tower V2 with history and item metadata.")
    parser.add_argument("--train",         type=Path,  default=ROOT / "data/processed/train.json")
    parser.add_argument("--val",           type=Path,  default=ROOT / "data/processed/val.json")
    parser.add_argument("--metadata",      type=Path,  default=ROOT / "data/raw/meta_Industrial_and_Scientific.json")
    parser.add_argument("--item2id",       type=Path,  default=ROOT / "data/processed/item2id.json")
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--batch-size",    type=int,   default=256)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int,   default=64)
    parser.add_argument("--num-negatives", type=int,   default=20)
    parser.add_argument("--temperature",   type=float, default=0.07)
    parser.add_argument("--output",        type=Path,  default=ROOT / "checkpoints/two_tower_v2_best.pt")
    return parser.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
