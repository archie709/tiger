"""Continue all five frozen CPU tokenizers on one GPU in separate training processes."""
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

from run import ROOT, digest, read, score, stage, train_tiger, write
from analyze import analyze


def configure(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required; run with GPU device access")


def worker(folder, config, data_dir):
    configure(config["threads"])
    stage(folder, "tiger", lambda: train_tiger(folder, config))
    stage(folder, "validation", lambda: score(folder, config, "val", data_dir))
    return config["beta"]


def run(args):
    configure(4)
    source_manifest = read(args.source / "manifest.json")
    config = source_manifest["config"]
    for category in ("inputs_sha256", "sources_sha256"):
        for path, checksum in source_manifest[category].items():
            if digest(Path(path)) != checksum: raise ValueError(f"Source/input changed: {path}")
    if source_manifest["environment"]["device"] != "cpu": raise ValueError("Expected frozen CPU RQ-VAE artifacts")
    environment = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": "cuda", "gpu": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "threads": config["threads"]}
    manifest = {"config": config, "inputs_sha256": source_manifest["inputs_sha256"], "sources_sha256": source_manifest["sources_sha256"], "environment": environment,
                "rqvae_origin": {"directory": str(args.source), "manifest_sha256": digest(args.source / "manifest.json"), "environment": source_manifest["environment"]},
                "continuation_source_sha256": digest(Path(__file__).resolve())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "manifest.json"
    if path.exists():
        if read(path) != manifest: raise ValueError("Continuation environment/config/source changed; use a new directory")
    else:
        if any(args.output_dir.iterdir()): raise ValueError("Output must be empty or have a matching manifest")
        write(path, manifest)
    groups = []
    for beta in config["betas"]:
        source = args.source / f"beta_{beta:g}"
        folder = args.output_dir / source.name
        folder.mkdir(exist_ok=True)
        marker = read(source / "rqvae.done.json")
        files = {**marker["artifacts"], **{name: digest(source / name) for name in ("rqvae.done.json", "rqvae.log", "config.json")}}
        for name, checksum in files.items():
            if digest(source / name) != checksum: raise ValueError(f"Source artifact changed: {source / name}")
            target = folder / name
            if target.exists():
                if digest(target) != checksum: raise ValueError(f"Destination artifact changed: {target}")
            else: shutil.copyfile(source / name, target)
        groups.append((folder, read(folder / "config.json")))
    configs = [{key: value for key, value in group.items() if key != "beta"} for _, group in groups]
    if any(group != configs[0] for group in configs): raise ValueError("Non-beta configs differ")
    analyze(args.output_dir)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(worker, folder, group, args.data_dir) for folder, group in groups]
        for future in as_completed(futures):
            print(f"validation complete beta={future.result():g}", flush=True)
            analyze(args.output_dir)
    best_folder, best_group = max(groups, key=lambda pair: (read(pair[0] / "val_metrics.json")["Recall@50"], read(pair[0] / "val_metrics.json")["NDCG@50"], -pair[1]["beta"]))
    write(args.output_dir / "selection.json", {"beta": best_group["beta"], "criterion": config["selection"], "validation_metrics": read(best_folder / "val_metrics.json")})
    analyze(args.output_dir)
    stage(best_folder, "test", lambda: score(best_folder, best_group, "test", args.data_dir))
    analyze(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",     type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("results_gpu"))
    parser.add_argument("--data-dir",   type=Path, default=ROOT / "data/processed")
    parser.add_argument("--workers",    type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.workers <= 5: parser.error("workers must be between 1 and 5")
    args.source, args.output_dir, args.data_dir = args.source.resolve(), args.output_dir.resolve(), args.data_dir.resolve()
    if args.source == args.output_dir: parser.error("Use a separate GPU output directory")
    with args.output_dir.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with args.source.with_suffix(".lock").open("r") as source_lock:
            fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            run(args)
