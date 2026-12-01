"""Train the registered two-moons allocation sweep from the cached teacher pairs."""

import argparse
import fcntl
import hashlib
import json
import os
import pickle
import platform
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from toy_2d.check_1rf import load_velocity
from toy_2d.rectified_flow import VelocityMLP, fit_velocity
from toy_2d.train_1rf import EULER_STEPS, MODEL_WIDTH, RUNS, TRAINING

ROOT = Path(__file__).resolve().parents[2]
PAIRS = RUNS / "reflow/pairs.npz"
FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.00)
SEEDS = tuple(range(2001, 2011))
TEACHER_ID = "sha256:6db789799fd329ad1108dff476044da5c090599868eff818514e81b60d675d8d"


def train_student(pairs, model_settings, training, device):
    torch.manual_seed(model_settings["seed"])
    model = VelocityMLP(width=model_settings["width"]).to(device)
    losses = fit_velocity(model, *pairs, **training)
    if len(losses) != training["updates"] or not np.isfinite(losses).all():
        raise RuntimeError("Training did not finish with finite losses.")
    return model


def is_complete(directory, expected, settings):
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(config.get(k) != v for k, v in expected.items()):
            return False
        commit = config.get("git_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            return False
        _, saved = load_velocity(directory / "checkpoint.pt")
        return saved["model"] == settings["model"] and saved["training"] == settings["training"]
    except (OSError, EOFError, ValueError, RuntimeError, pickle.UnpicklingError, KeyError, TypeError):
        return False


def train_and_save(directory, pairs, settings, config, commit):
    directory.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        # Protect the checkpoint and its metadata when the same seed is run twice.
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        if is_complete(directory, config, settings):
            print(f"Skipping completed {directory}", flush=True)
            return

        print(f"Training {directory}", flush=True)
        model = train_student(pairs, settings["model"], settings["training"], settings["device"])
        checkpoint = {"model_state": model.cpu().state_dict(), "settings": settings}
        with TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp)
            torch.save(checkpoint, stage / "checkpoint.pt")
            (stage / "config.json").write_text(
                json.dumps({**config, "git_commit": commit}, indent=2) + "\n", encoding="utf-8"
            )
            # Publish the metadata last, so an interrupted write can be retried.
            (directory / "config.json").unlink(missing_ok=True)
            (stage / "checkpoint.pt").replace(directory / "checkpoint.pt")
            (stage / "config.json").replace(directory / "config.json")
    finally:
        os.close(directory_fd)


def run_sweep(checkpoint_root, seeds, device, *, updates=TRAINING["updates"]):
    teacher = RUNS / "1rf/checkpoint.pt"
    teacher_id = "sha256:" + hashlib.sha256(teacher.read_bytes()).hexdigest()
    if teacher_id != TEACHER_ID:
        raise ValueError(f"Frozen teacher checksum differs from the output contract: {teacher}")

    with np.load(PAIRS, allow_pickle=False) as archive:
        pairs = tuple(torch.from_numpy(archive[key]) for key in ("x0", "x1"))
    if any(pair.shape != (8192, 2) for pair in pairs):
        raise ValueError(f"Expected 8,192 ordered teacher pairs in {PAIRS}")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    reflow = json.loads(PAIRS.with_name("settings.json").read_text(encoding="utf-8"))
    for seed in seeds:
        for fraction in FRACTIONS:
            training = {**TRAINING, "seed": seed, "updates": updates, "initial_time_fraction": fraction}
            batch_size = training["batch_size"]
            config = {
                "fraction": fraction,
                "seed": seed,
                "t0_count": int(batch_size * fraction),
                "updates": updates,
                "batch_size": batch_size,
                "teacher_id": teacher_id,
            }
            settings = {
                "model": {"width": MODEL_WIDTH, "seed": seed},
                "training": training,
                "pairs": PAIRS.relative_to(ROOT).as_posix(),
                "reflow": reflow,
                "euler_steps": list(EULER_STEPS),
                "device": str(device),
                "python": platform.python_version(),
                "torch_version": str(torch.__version__),
            }
            directory = checkpoint_root / f"frac-{fraction:.2f}" / f"seed-{seed}"
            train_and_save(directory, pairs, settings, config, commit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="train all five fractions for one seed")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    torch.set_num_threads(2)
    run_sweep(args.checkpoint_root, SEEDS if args.seed is None else (args.seed,), device)


if __name__ == "__main__":
    main()
