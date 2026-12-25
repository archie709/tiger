import argparse
import json
from pathlib import Path

import numpy as np
import torch

try:
    from .rqvae import RQVAE
except ImportError:
    from rqvae import RQVAE


ROOT = Path(__file__).resolve().parents[4]


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    codebook_sizes = checkpoint.get("codebook_sizes", checkpoint["codebook_size"])
    model = RQVAE(checkpoint["input_dim"], checkpoint["latent_dim"], checkpoint["num_codebooks"], codebook_sizes)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def export_sids(args):
    embeddings = np.load(args.embeddings).astype(np.float32)
    with args.item_ids.open("r", encoding="utf-8") as f: item_ids = json.load(f)
    if len(embeddings) != len(item_ids): raise ValueError(f"Embedding rows ({len(embeddings)}) and item IDs ({len(item_ids)}) do not match")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.checkpoint, device)
    all_codes = []
    with torch.no_grad():
        for start in range(0, len(embeddings), args.batch_size):
            batch = torch.from_numpy(embeddings[start:start + args.batch_size]).to(device)
            all_codes.append(model.encode_codes(batch).cpu())
    codes = torch.cat(all_codes).tolist()
    item_sids = {str(item_id): sid for item_id, sid in zip(item_ids, codes)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump(item_sids, f)

    used_codes = [len({sid[layer] for sid in codes}) for layer in range(checkpoint["num_codebooks"])]
    codebook_sizes = checkpoint.get("codebook_sizes", [checkpoint["codebook_size"]] * checkpoint["num_codebooks"])
    utilization = [used / size for used, size in zip(used_codes, codebook_sizes)]
    unique_sids = len({tuple(sid) for sid in codes})
    collisions = len(codes) - unique_sids
    stats = {"items": len(codes), "sid_length": checkpoint["num_codebooks"], "codebook_sizes": codebook_sizes, "codebook_utilization": utilization, "used_codes_per_layer": used_codes, "unique_sid_combinations": unique_sids, "sid_collisions": collisions, "collision_rate": collisions / len(codes), "output": str(args.output)}
    print(json.dumps(stats, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Export TIGER V1 semantic IDs.")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "data/processed/tiger/item_semantic_embeddings.npy")
    parser.add_argument("--item-ids",   type=Path, default=ROOT / "data/processed/tiger/item_ids.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/tiger_rqvae_v1_best.pt")
    parser.add_argument("--output",     type=Path, default=ROOT / "data/processed/tiger/item_sids.json")
    parser.add_argument("--batch-size", type=int,  default=512)
    return parser.parse_args()


if __name__ == "__main__":
    export_sids(parse_args())
