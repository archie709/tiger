"""Extend beta search while preserving the original CPU tokenizer / GPU TIGER protocol."""
import argparse
import fcntl
import multiprocessing
import os
import platform
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from run import ROOT, digest, read, stage, train_rqvae, write
from continue_gpu import configure, worker
from analyze import analyze

HERE = Path(__file__).resolve().parent
BETAS = [4, 6, 8, 10, 20]


def verify_manifest(manifest):
    for category in ("inputs_sha256", "sources_sha256"):
        for filename, checksum in manifest[category].items():
            if digest(Path(filename)) != checksum: raise ValueError(f"Changed source/input: {filename}")


def save_manifest(output, manifest):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        if read(path) != manifest: raise ValueError("Manifest changed; use a new output directory")
    else:
        if any(output.iterdir()): raise ValueError("Output directory must be empty")
        write(path, manifest)


def select(output, betas):
    folders = [output / f"beta_{beta:g}" for beta in betas]
    if not all((folder / "validation.done.json").exists() for folder in folders): return
    best = max(folders, key=lambda folder: (read(folder / "val_metrics.json")["Recall@50"], read(folder / "val_metrics.json")["NDCG@50"], -read(folder / "config.json")["beta"]))
    write(output / "selection.json", {"beta": read(best / "config.json")["beta"], "criterion": read(output / "manifest.json")["config"]["selection"], "validation_metrics": read(best / "val_metrics.json"), "scope": "validation_only"})


def combined(args):
    old_manifest, new_manifest = read(args.reference / "manifest.json"), read(args.gpu_output / "manifest.json")
    old_common = {key: value for key, value in old_manifest["config"].items() if key != "betas"}
    new_common = {key: value for key, value in new_manifest["config"].items() if key != "betas"}
    if old_common != new_common or old_manifest["inputs_sha256"] != new_manifest["inputs_sha256"]: raise ValueError("Original and extended experiments differ beyond beta")
    betas = sorted(old_manifest["config"]["betas"] + new_manifest["config"]["betas"])
    if len(set(betas)) != len(betas): raise ValueError("Duplicate beta")
    manifest = {"config": {**old_common, "betas": betas}, "test_policy": "validation_only", "inputs_sha256": old_manifest["inputs_sha256"],
                "origins": {str(args.reference): digest(args.reference / "manifest.json"), str(args.gpu_output): digest(args.gpu_output / "manifest.json")}}
    save_manifest(args.combined_output, manifest)
    for source in (args.reference, args.gpu_output):
        for beta in read(source / "manifest.json")["config"]["betas"]:
            target, origin = args.combined_output / f"beta_{beta:g}", source / f"beta_{beta:g}"
            if target.is_symlink():
                if target.resolve() != origin: raise ValueError(f"Unexpected link: {target}")
            elif target.exists(): raise ValueError(f"Refusing to replace {target}")
            else: target.symlink_to(origin, target_is_directory=True)
    select(args.combined_output, betas)
    analyze(args.combined_output)


def cpu_phase(args):
    if torch.cuda.is_available(): raise RuntimeError("CPU tokenizer phase must run with CUDA_VISIBLE_DEVICES='' to match the previous RQ-VAE environment")
    reference = read(args.reference / "manifest.json")
    verify_manifest(reference)
    config = {**reference["config"], "betas": BETAS}
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    manifest = {"config": config, "inputs_sha256": reference["inputs_sha256"], "sources_sha256": reference["sources_sha256"],
                "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": "cpu", "threads": config["threads"]},
                "reference": {"directory": str(args.reference), "manifest_sha256": digest(args.reference / "manifest.json")}, "expansion_source_sha256": digest(Path(__file__)), "test_policy": "validation_only"}
    if manifest["environment"] != reference["rqvae_origin"]["environment"]: raise ValueError("CPU RQ-VAE environment differs from original")
    save_manifest(args.cpu_output, manifest)
    paths = reference["inputs_sha256"]
    embeddings_path = next(Path(path) for path in paths if path.endswith("item_semantic_embeddings.npy"))
    ids_path = next(Path(path) for path in paths if path.endswith("item_ids.json"))
    data_dir = embeddings_path.parents[1]
    embeddings, item_ids = np.load(embeddings_path).astype(np.float32), read(ids_path)
    if embeddings.shape != (len(item_ids), 384) or not np.isfinite(embeddings).all(): raise ValueError("Invalid embedding mapping")
    splits = {split: read(data_dir / f"{split}.json") for split in ("train", "val", "test")}
    for beta in BETAS:
        folder = args.cpu_output / f"beta_{beta:g}"
        folder.mkdir(exist_ok=True)
        group = {key: value for key, value in config.items() if key != "betas"}
        group["beta"] = beta
        path = folder / "config.json"
        if path.exists() and read(path) != group: raise ValueError("Changed group configuration")
        write(path, group)
        stage(folder, "rqvae", lambda: train_rqvae(folder, group, embeddings, item_ids, splits))
        analyze(args.cpu_output)


def gpu_phase(args):
    source = read(args.cpu_output / "manifest.json")
    reference = read(args.reference / "manifest.json")
    verify_manifest(source)
    configure(source["config"]["threads"])
    environment = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": "cuda", "gpu": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "threads": source["config"]["threads"]}
    if environment != reference["environment"]: raise ValueError("GPU environment differs from the original five groups")
    manifest = {"config": source["config"], "inputs_sha256": source["inputs_sha256"], "sources_sha256": source["sources_sha256"], "environment": environment,
                "rqvae_origin": {"directory": str(args.cpu_output), "manifest_sha256": digest(args.cpu_output / "manifest.json"), "environment": source["environment"]}, "expansion_source_sha256": digest(Path(__file__)), "test_policy": "validation_only"}
    save_manifest(args.gpu_output, manifest)
    groups = []
    for beta in BETAS:
        origin, folder = args.cpu_output / f"beta_{beta:g}", args.gpu_output / f"beta_{beta:g}"
        folder.mkdir(exist_ok=True)
        marker = read(origin / "rqvae.done.json")
        files = {**marker["artifacts"], **{name: digest(origin / name) for name in ("rqvae.done.json", "rqvae.log", "config.json")}}
        for name, checksum in files.items():
            if digest(origin / name) != checksum: raise ValueError(f"Changed tokenizer artifact: {origin / name}")
            target = folder / name
            if target.exists():
                if digest(target) != checksum: raise ValueError(f"Changed copied artifact: {target}")
            else: shutil.copyfile(origin / name, target)
        groups.append((folder, read(folder / "config.json")))
    combined(args)
    input_path = next(Path(path) for path in source["inputs_sha256"] if path.endswith("/train.json"))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(worker, folder, group, input_path.parent) for folder, group in groups]
        for future in as_completed(futures):
            print(f"validation complete beta={future.result():g}", flush=True)
            select(args.gpu_output, BETAS)
            analyze(args.gpu_output)
            combined(args)
    select(args.gpu_output, BETAS)
    analyze(args.gpu_output)
    combined(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",           choices=["rqvae", "gpu"], required=True)
    parser.add_argument("--reference",       type=Path, default=HERE / "results_gpu")
    parser.add_argument("--cpu-output",      type=Path, default=HERE / "results_extended_cpu")
    parser.add_argument("--gpu-output",      type=Path, default=HERE / "results_extended_gpu")
    parser.add_argument("--combined-output", type=Path, default=HERE / "results_all_10")
    parser.add_argument("--workers",         type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.workers <= 5: parser.error("workers must be 1..5")
    for name in ("reference", "cpu_output", "gpu_output", "combined_output"): setattr(args, name, getattr(args, name).resolve())
    if len({args.reference, args.cpu_output, args.gpu_output, args.combined_output}) != 4: parser.error("All experiment directories must be distinct")
    output = args.cpu_output if args.phase == "rqvae" else args.gpu_output
    with output.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu_phase(args) if args.phase == "rqvae" else gpu_phase(args)
