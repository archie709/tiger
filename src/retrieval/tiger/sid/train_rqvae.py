import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .rqvae import RQVAE
except ImportError:
    from rqvae import RQVAE


ROOT = Path(__file__).resolve().parents[4]
SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def save_checkpoint(model, output_path, epoch, loss):
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    checkpoint = {"model_state_dict": state_dict, "input_dim": model.input_dim, "latent_dim": model.latent_dim, "num_codebooks": model.num_codebooks, "codebook_size": model.codebook_size, "codebook_sizes": model.codebook_sizes, "usage_weight": model.usage_weight, "best_epoch": epoch, "best_loss": loss}
    torch.save(checkpoint, output_path)


def evaluate(model, embeddings, batch_size, device):
    model.eval()
    totals = np.zeros(4, dtype=np.float64)
    all_codes = []
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            batch = torch.from_numpy(embeddings[start:start + batch_size]).to(device)
            _, codes, total, reconstruction, quantization, usage = model(batch)
            totals += np.array([total.item(), reconstruction.item(), quantization.item(), usage.item()]) * len(batch)
            all_codes.extend(map(tuple, codes.cpu().tolist()))
    total, reconstruction, quantization, usage = totals / len(embeddings)
    used_codes = [len({sid[layer] for sid in all_codes}) for layer in range(model.num_codebooks)]
    groups = Counter(all_codes)
    unique_sids = len(groups)
    collisions = len(all_codes) - unique_sids
    return {"total_loss": float(total), "reconstruction_loss": float(reconstruction), "quantization_loss": float(quantization), "usage_loss": float(usage), "used_codes_per_layer": used_codes, "utilization": [used / size for used, size in zip(used_codes, model.codebook_sizes)], "unique_sids": unique_sids, "collisions": collisions, "collision_rate": collisions / len(all_codes), "max_collision_group_size": max(groups.values())}


def train(args):
    set_seed()
    embeddings = np.load(args.embeddings).astype(np.float32)
    if embeddings.ndim != 2 or embeddings.shape[1] != 384: raise ValueError(f"Expected embeddings with shape [N, 384], got {embeddings.shape}")
    dataset = TensorDataset(torch.from_numpy(embeddings))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codebook_sizes = getattr(args, "layer_codebook_sizes", None) or [args.codebook_size] * args.num_codebooks
    if len(codebook_sizes) != args.num_codebooks: raise ValueError("--layer-codebook-sizes must match --num-codebooks")
    model = RQVAE(embeddings.shape[1], args.latent_dim, args.num_codebooks, codebook_sizes, usage_weight=args.usage_weight).to(device)
    if args.codebook_init == "kmeans":
        with torch.no_grad(): latent = model.encode(torch.from_numpy(embeddings).to(device))
        model.quantizer.initialize_kmeans(latent)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"device={device}, items={len(dataset)}, input_dim={embeddings.shape[1]}, latent_dim={args.latent_dim}, codebook_sizes={codebook_sizes}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for (batch,) in loader:
            batch = batch.to(device)
            _, _, total_loss, _, _, _ = model(batch)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        metrics = evaluate(model, embeddings, args.batch_size, device)
        is_best = metrics["total_loss"] < best_loss
        if is_best:
            best_loss = metrics["total_loss"]
            save_checkpoint(model, args.output, epoch, best_loss)
        print(f"epoch={epoch}/{args.epochs}, total_loss={metrics['total_loss']:.6f}, reconstruction_loss={metrics['reconstruction_loss']:.6f}, quantization_loss={metrics['quantization_loss']:.6f}, usage_loss={metrics['usage_loss']:.6f}, used_codes={metrics['used_codes_per_layer']}, utilization={[round(value, 4) for value in metrics['utilization']]}, unique_sids={metrics['unique_sids']}, collisions={metrics['collisions']}, collision_rate={metrics['collision_rate']:.6f}, best={is_best}")

    checkpoint = torch.load(args.output, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate(model, embeddings, args.batch_size, device)
    summary = {"codebook_sizes": codebook_sizes, "codebook_init": args.codebook_init, "usage_weight": args.usage_weight, "best_epoch": checkpoint["best_epoch"], "checkpoint": str(args.output), **metrics}
    print(json.dumps(summary, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train the TIGER V1 RQ-VAE.")
    parser.add_argument("--embeddings",    type=Path,  default=ROOT / "data/processed/tiger/item_semantic_embeddings.npy")
    parser.add_argument("--epochs",        type=int,   default=200)
    parser.add_argument("--batch-size",    type=int,   default=256)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--latent-dim",    type=int,   default=64)
    parser.add_argument("--num-codebooks", type=int,   default=3)
    parser.add_argument("--codebook-size", type=int,   default=256)
    parser.add_argument("--layer-codebook-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--codebook-init", choices=["random", "kmeans"], default="kmeans")
    parser.add_argument("--usage-weight",  type=float, default=0.01)
    parser.add_argument("--output",        type=Path,  default=ROOT / "checkpoints/tiger_rqvae_v1_best.pt")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
