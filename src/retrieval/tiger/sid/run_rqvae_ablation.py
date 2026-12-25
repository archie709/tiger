import argparse
import json
from pathlib import Path
from types import SimpleNamespace

try:
    from .train_rqvae import train
except ImportError:
    from train_rqvae import train


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIGS = [[64, 256, 256], [64, 128, 256], [128, 128, 256], [128, 256, 256]]


def parse_config(value):
    sizes = [int(size) for size in value.split(",")]
    if len(sizes) != 3: raise argparse.ArgumentTypeError("Each codebook config must contain three comma-separated sizes")
    return sizes


def run(args):
    results = []
    configs = [[size] * 3 for size in args.codebook_sizes] if args.codebook_sizes else args.codebook_configs or DEFAULT_CONFIGS
    for codebook_sizes in configs:
        name = "-".join(map(str, codebook_sizes))
        output = args.checkpoint_dir / f"tiger_rqvae_v1_k{name}_best.pt"
        config = SimpleNamespace(embeddings=args.embeddings, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, latent_dim=args.latent_dim, num_codebooks=3, codebook_size=max(codebook_sizes), layer_codebook_sizes=codebook_sizes, codebook_init=args.codebook_init, usage_weight=args.usage_weight, output=output)
        results.append(train(config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump(results, f, indent=2)
    print(json.dumps({"experiments": len(results), "output": str(args.output)}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Run TIGER RQ-VAE codebook-size ablations.")
    parser.add_argument("--embeddings",     type=Path,  default=ROOT / "data/processed/tiger/item_semantic_embeddings.npy")
    parser.add_argument("--epochs",         type=int,   default=200)
    parser.add_argument("--batch-size",     type=int,   default=256)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--latent-dim",     type=int,   default=64)
    parser.add_argument("--codebook-sizes", type=int,   nargs="+", default=None)
    parser.add_argument("--codebook-configs", type=parse_config, nargs="+", default=None)
    parser.add_argument("--codebook-init",  choices=["random", "kmeans"], default="kmeans")
    parser.add_argument("--usage-weight",   type=float, default=0.01)
    parser.add_argument("--checkpoint-dir", type=Path,  default=ROOT / "checkpoints")
    parser.add_argument("--output",         type=Path,  default=ROOT / "outputs/results/tiger_rqvae_mixed_ablation.json")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
