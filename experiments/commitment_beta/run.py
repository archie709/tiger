"""Isolated, resumable commitment-beta experiment; baseline modules are read only."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.retrieval.tiger.sid.rqvae import RQVAE
from src.retrieval.tiger.sid.train_rqvae import evaluate as evaluate_rqvae, save_checkpoint
from src.retrieval.tiger.generation import train as generation, retrieve as retrieval
from src.retrieval.tiger.generation.build_sid_sequences import convert_sequences
from src.retrieval.tiger.generation.build_generation_data import build_samples, validate_users
from src.evaluation.evaluate import evaluate


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): hasher.update(block)
    return hasher.hexdigest()


def stage(folder, name, action):
    marker = folder / f"{name}.done.json"
    if marker.exists():
        for relative, checksum in read(marker)["artifacts"].items():
            if digest(folder / relative) != checksum: raise ValueError(f"Changed artifact: {folder / relative}")
        print(f"skip {folder.name}/{name}", flush=True)
        return
    print(f"start {folder.name}/{name}", flush=True)
    started = time.time()
    with (folder / f"{name}.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        artifacts = action()
    write(marker, {"seconds": time.time() - started, "artifacts": {str(path.relative_to(folder)): digest(path) for path in artifacts}})
    print(f"done {folder.name}/{name} seconds={time.time() - started:.1f}", flush=True)


def train_rqvae(folder, config, embeddings, item_ids, splits):
    cfg = config["rqvae"]
    generation.set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sizes = cfg["codebook_sizes"]
    model = RQVAE(embeddings.shape[1], cfg["latent_dim"], len(sizes), sizes, config["beta"], cfg["usage_weight"]).to(device)
    if cfg["codebook_init"] == "kmeans":
        with torch.no_grad(): latent = model.encode(torch.from_numpy(embeddings).to(device))
        model.quantizer.initialize_kmeans(latent)
    loader = DataLoader(TensorDataset(torch.from_numpy(embeddings)), batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(config["seed"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best_loss = float("inf")
    checkpoint_path = folder / "rqvae.pt"
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for (batch,) in loader:
            loss = model(batch.to(device))[2]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        metrics = evaluate_rqvae(model, embeddings, cfg["batch_size"], device)
        if metrics["total_loss"] < best_loss:
            best_loss = metrics["total_loss"]
            save_checkpoint(model, checkpoint_path, epoch, best_loss)
        print(json.dumps({"epoch": epoch, **metrics}), flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint.update(commitment_weight=config["beta"], seed=config["seed"], experiment_config=config)
    torch.save(checkpoint, checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    metrics = evaluate_rqvae(model, embeddings, cfg["batch_size"], device)
    with torch.no_grad():
        codes = torch.cat([model.encode_codes(torch.from_numpy(batch).to(device)).cpu() for batch in np.array_split(embeddings, max(1, int(np.ceil(len(embeddings) / cfg["batch_size"]))))]).numpy()
    item_sids = {str(item): sid for item, sid in zip(item_ids, codes.tolist())}
    perplexities = []
    for layer, size in enumerate(sizes):
        counts = np.bincount(codes[:, layer], minlength=size)
        probabilities = counts[counts > 0] / len(codes)
        perplexities.append(float(np.exp(-(probabilities * np.log(probabilities)).sum())))
    groups = Counter(map(tuple, codes.tolist()))
    metrics.update(beta=config["beta"], best_epoch=checkpoint["best_epoch"], reconstruction_mse=metrics["reconstruction_loss"], perplexity_per_layer=perplexities,
                   collision_item_fraction=sum(count for count in groups.values() if count > 1) / len(codes), items=len(codes), codebook_sizes=sizes)
    assert metrics["unique_sids"] == len(groups)
    write(folder / "rqvae_metrics.json", metrics)
    write(folder / "item_sids.json", item_sids)
    converted = {split: convert_sequences(rows, item_sids, split, len(sizes))[0] for split, rows in splits.items()}
    samples = build_samples(converted["train"], converted["val"], converted["test"])
    artifacts = [checkpoint_path, folder / "rqvae_metrics.json", folder / "item_sids.json"]
    for split, rows in samples.items():
        path = folder / f"generation_{split}.json"
        write(path, rows)
        artifacts.append(path)
    return artifacts


def train_tiger(folder, config):
    args = SimpleNamespace(**config["tiger"], seed=config["seed"], codebook_sizes=config["rqvae"]["codebook_sizes"], train=folder / "generation_train.json", val=folder / "generation_val.json", output=folder / "tiger.pt")
    generation.train(args)
    return [args.output]


def score(folder, config, split, data_dir):
    predictions = folder / f"{split}_topk.json"
    args = SimpleNamespace(**config["retrieval"], test_data=folder / f"generation_{split}.json", item_sids=folder / "item_sids.json", train=data_dir / "train.json", history_extra=data_dir / "val.json" if split == "test" else None, checkpoint=folder / "tiger.pt", output=predictions)
    retrieval.retrieve(args)
    truth_path = data_dir / f"{split}.json"
    truth, ranked = read(truth_path), read(predictions)
    if set(truth) != set(ranked): raise ValueError("Evaluation user coverage mismatch")
    if any(len(items) != len(set(items)) for items in ranked.values()): raise ValueError("Duplicate recommendations")
    if any(len(items) != 1 for items in truth.values()): raise ValueError("Expected single held-out target")
    output = folder / f"{split}_metrics.json"
    evaluate(predictions, truth_path, output, [10, 20, 50])
    return [predictions, output]


def run(args):
    config = read(args.config)
    if config["betas"] != [0.1, 0.25, 0.5, 1.0, 2.0]: raise ValueError("Expected the five required beta values")
    if config["retrieval"]["topk"] < 50: raise ValueError("topk must be at least 50")
    if any(config[key]["epochs"] < 1 for key in ("rqvae", "tiger")): raise ValueError("Epochs must be positive")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
    data_dir = args.data_dir.resolve()
    inputs = [data_dir / f"{split}.json" for split in ("train", "val", "test")]
    inputs += [data_dir / "tiger/item_semantic_embeddings.npy", data_dir / "tiger/item_ids.json"]
    sources = sorted((ROOT / "src/retrieval/tiger").rglob("*.py")) + [ROOT / "src/evaluation/evaluate.py", Path(__file__).resolve()]
    environment = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu", "threads": config["threads"]}
    manifest = {"config": config, "inputs_sha256": {str(path): digest(path) for path in inputs}, "sources_sha256": {str(path): digest(path) for path in sources}, "environment": environment}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest: raise ValueError("Config, inputs, source or environment changed; use a new output directory")
    else:
        if any(args.output_dir.iterdir()): raise ValueError("Refusing to use nonempty directory without manifest")
        write(manifest_path, manifest)
    embeddings = np.load(inputs[3]).astype(np.float32)
    item_ids = read(inputs[4])
    if embeddings.shape != (len(item_ids), 384) or not np.isfinite(embeddings).all(): raise ValueError("Invalid embeddings")
    if len(set(map(str, item_ids))) != len(item_ids): raise ValueError("Duplicate item IDs")
    splits = {split: read(data_dir / f"{split}.json") for split in ("train", "val", "test")}
    validate_users(splits["train"], splits["val"], splits["test"])
    if not splits["train"] or any(not items for items in splits["train"].values()): raise ValueError("Empty training history")
    level = ["rqvae", "tiger", "validation", "final"].index(args.through)
    folders = []
    for beta in config["betas"]:
        folder = args.output_dir / f"beta_{beta:g}"
        folder.mkdir(exist_ok=True)
        group = {key: value for key, value in config.items() if key != "betas"}
        group["beta"] = beta
        config_path = folder / "config.json"
        if config_path.exists() and read(config_path) != group: raise ValueError(f"Config changed: {config_path}")
        write(config_path, group)
        folders.append((folder, group))
    # Finish all five RQ-VAEs first, so limited CPU runs still yield a full tokenizer comparison.
    for folder, group in folders: stage(folder, "rqvae", lambda: train_rqvae(folder, group, embeddings, item_ids, splits))
    if level >= 1:
        for folder, group in folders: stage(folder, "tiger", lambda: train_tiger(folder, group))
    if level >= 2:
        for folder, group in folders: stage(folder, "validation", lambda: score(folder, group, "val", data_dir))
        best_folder, best_group = max(folders, key=lambda pair: (read(pair[0] / "val_metrics.json")["Recall@50"], read(pair[0] / "val_metrics.json")["NDCG@50"], -pair[1]["beta"]))
        selection = {"beta": best_group["beta"], "criterion": config["selection"], "validation_metrics": read(best_folder / "val_metrics.json")}
        write(args.output_dir / "selection.json", selection)
        if level >= 3: stage(best_folder, "test", lambda: score(best_folder, best_group, "test", data_dir))
    from analyze import analyze
    analyze(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",     type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--data-dir",   type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--through",    choices=["rqvae", "tiger", "validation", "final"], default="final")
    arguments = parser.parse_args()
    arguments.output_dir = arguments.output_dir.resolve()
    # Exclusive process lock is released by the OS even after interruption.
    import fcntl
    arguments.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output_dir.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(arguments)
