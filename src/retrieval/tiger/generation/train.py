import argparse
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .model import SIDTokenizer, TigerTransformer
except ImportError:
    from model import SIDTokenizer, TigerTransformer


ROOT = Path(__file__).resolve().parents[4]
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class GenerationDataset(Dataset):
    def __init__(self, path, tokenizer):
        with path.open("r", encoding="utf-8") as f: self.rows = json.load(f)
        self.tokenizer = tokenizer
        self.max_input_length = 0
        for row in self.rows:
            history = tokenizer.encode_history(row["history_sids"])
            tokenizer.encode_sid(row["target_sid"])
            self.max_input_length = max(self.max_input_length, len(history) + tokenizer.sid_length - 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        history = self.tokenizer.encode_history(row["history_sids"])
        target = self.tokenizer.encode_sid(row["target_sid"])
        input_ids = history + target[:-1]
        labels = [-100] * (len(history) - 1) + target
        return input_ids, labels


def collate_batch(batch, pad_token_id):
    max_length = max(len(input_ids) for input_ids, _ in batch)
    input_ids = torch.full((len(batch), max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_length), dtype=torch.bool)
    labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for row, (tokens, targets) in enumerate(batch):
        length = len(tokens)
        input_ids[row, :length] = torch.tensor(tokens)
        attention_mask[row, :length] = True
        labels[row, :length] = torch.tensor(targets)
    return input_ids, attention_mask, labels


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = 0.0
    target_count = 0
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        count = (labels != -100).sum().item()
        loss_sum += loss.item() * count
        target_count += count
    return loss_sum / target_count


def train(args):
    set_seed(args.seed)
    tokenizer = SIDTokenizer(args.codebook_sizes)
    train_data = GenerationDataset(args.train, tokenizer)
    val_data = GenerationDataset(args.val, tokenizer)
    if not train_data or not val_data: raise ValueError("Training and validation data must not be empty")
    max_seq_len = max(train_data.max_input_length, val_data.max_input_length)
    collate = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TigerTransformer(tokenizer.vocab_size, max_seq_len, tokenizer.pad_token_id, args.hidden_dim, args.num_layers, args.num_heads, args.ffn_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val_loss = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"device": str(device), "train_samples": len(train_data), "val_samples": len(val_data), "max_seq_len": max_seq_len, "tokenizer": tokenizer.config()}))

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        with torch.no_grad(): val_loss = run_epoch(model, val_loader, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "model_config": model.model_config, "tokenizer_config": tokenizer.config(), "seed": args.seed}
            torch.save(checkpoint, args.output)
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} best_val_loss={best_val_loss:.6f}")
    print(f"best_checkpoint={args.output} best_val_loss={best_val_loss:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the TIGER V1 decoder-only Transformer from scratch.")
    parser.add_argument("--train",          type=Path,  default=ROOT / "data/processed/tiger/generation_train.json")
    parser.add_argument("--val",            type=Path,  default=ROOT / "data/processed/tiger/generation_val.json")
    parser.add_argument("--epochs",         type=int,   default=50)
    parser.add_argument("--batch-size",     type=int,   default=128)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--hidden-dim",     type=int,   default=128)
    parser.add_argument("--num-layers",     type=int,   default=3)
    parser.add_argument("--num-heads",      type=int,   default=4)
    parser.add_argument("--ffn-dim",        type=int,   default=512)
    parser.add_argument("--dropout",        type=float, default=0.1)
    parser.add_argument("--codebook-sizes", type=int,   nargs="+", default=[256, 256, 256])
    parser.add_argument("--seed",            type=int,   default=SEED)
    parser.add_argument("--output",          type=Path,  default=ROOT / "checkpoints/tiger_transformer_v1_best.pt")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
