"""Run the registered CIFAR-10 H3 fine-tunes and save resumable checkpoints."""

import argparse
import fcntl
import math
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from .cifar_eval import IMAGE_GENERATION, RELEASE_SHA, SHAPE, digest, load_model
from .cifar_timing import (
    DROPOUT_SEED, FRACTION, ORDER_SEED, PAIR_SEED, REFLOW_STEPS, TIME_SEED,
    native_times, reflow_loss, time_pairs,
)

PAIR_COUNT = 8192
PAIR_BATCH_SIZE = 16
BATCH_SIZE = 128
UPDATES = 2000
SAVE_EVERY = 100
CONDITIONS = (("standard", 0.0), ("allocated", FRACTION))


def atomic_save(payload, path):
    # Only the runner holding the output directory lock writes the temporary file.
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def shared_pairs(path, model, flow, device, count):
    metadata = {"release_sha256": RELEASE_SHA, "count": count, "seed": PAIR_SEED,
                "euler_steps": REFLOW_STEPS, "batch_size": PAIR_BATCH_SIZE}
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["metadata"] != metadata:
            raise ValueError(f"Pair cache provenance does not match this run: {path}")
        pairs = saved["z0"], saved["x1"]
        if any(x.shape != (count, *SHAPE) or x.dtype != torch.float32
               or not torch.isfinite(x).all().item() for x in pairs):
            raise ValueError(f"Invalid reflow tensors in {path}")
    else:
        print(f"Generating {count:,} shared reflow pairs with {REFLOW_STEPS} Euler steps", flush=True)
        pairs, timing = time_pairs(model, flow, device, PAIR_BATCH_SIZE, count // PAIR_BATCH_SIZE, warmup=0)
        atomic_save({"metadata": metadata, "z0": pairs[0], "x1": pairs[1]}, path)
        print(f"Saved {path} ({timing['pairs_per_second']:.2f} pairs/s)", flush=True)
    return pairs, digest(path)


def restore_training(path, model, optimizer, ema, order, time_rng, device, metadata, target):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    step = saved["step"]
    if saved["metadata"] != metadata or not 0 < step <= target or saved["ema"]["num_updates"] != step:
        raise ValueError(f"Checkpoint settings or update count do not match this run: {path}")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    ema_state = saved["ema"]
    ema_state["shadow_params"] = [tensor.to(device) for tensor in ema_state["shadow_params"]]
    ema.load_state_dict(ema_state)
    rng = saved["rng"]
    order.set_state(rng["order"])
    time_rng.set_state(rng["time"])
    torch.set_rng_state(rng["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["torch_cuda"], device)
    return step


def save_training(path, model, optimizer, ema, order, time_rng, device, metadata, step):
    optimizer_state = optimizer.state_dict()
    # The official warmup returns a NumPy scalar. Save a plain float for restricted loading.
    for group in optimizer_state["param_groups"]:
        group["lr"] = float(group["lr"])
    rng = {"order": order.get_state(), "time": time_rng.get_state(), "torch_cpu": torch.get_rng_state()}
    if device.type == "cuda":
        rng["torch_cuda"] = torch.cuda.get_rng_state(device)
    atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer_state,
                 "step": step, "rng": rng, "metadata": metadata}, path)


def train_condition(model, pairs, config, losses, ema_class, metadata, path, target, *, resume_from=None):
    device = config.device
    fraction, batch_size = metadata["fraction"], metadata["batch_size"]
    torch.manual_seed(DROPOUT_SEED)
    order = torch.Generator().manual_seed(ORDER_SEED)
    time_rng = torch.Generator(device=device).manual_seed(TIME_SEED)
    optimizer = losses.get_optimizer(config, model.parameters())
    optimize = losses.optimization_manager(config)
    ema = ema_class(model.parameters(), decay=config.model.ema_rate)
    model.train()

    source = resume_from or (path if path.exists() else None)
    step = 0
    if source is not None:
        step = restore_training(source, model, optimizer, ema, order, time_rng, device, metadata, target)
        print(f"Loaded {source} at {step}/{target} updates", flush=True)

    for step in range(step, target):
        indices = torch.randperm(len(pairs[0]), generator=order)[:batch_size]
        z0, endpoints = (tensor[indices].to(device) for tensor in pairs)
        times = native_times(batch_size, fraction, device, time_rng)
        optimizer.zero_grad()
        loss = reflow_loss(model, z0, endpoints, times)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite loss at update {step + 1} for fraction {fraction:.2f}")
        loss.backward()
        optimize(optimizer, model.parameters(), step=step)
        ema.update(model.parameters())

        completed = step + 1
        if completed == 1 or completed % SAVE_EVERY == 0 or completed == target:
            save_training(path, model, optimizer, ema, order, time_rng, device, metadata, completed)
            print(f"Saved {path} at {completed}/{target} updates (loss {value:.6g})", flush=True)
    model.zero_grad(set_to_none=True)


def verify_evaluator(path, expected_step, config, model_utils, ema_class):
    _, step = load_model(path, config, model_utils, ema_class)
    if step != expected_step:
        raise ValueError(f"Evaluator loaded step {step} from {path}, expected {expected_step}")
    print(f"Evaluator loaded {path} at step {step}", flush=True)


def run(checkpoint, output, device, gpu, smoke):
    if digest(checkpoint) != RELEASE_SHA:
        raise ValueError("Use the registered undistilled CIFAR-10 2-RF release checkpoint")

    sys.path.insert(0, str(IMAGE_GENERATION))
    import losses
    from configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config as get_eval_config
    from configs.rectified_flow.cifar10_rf_gaussian_reflow_train import get_config
    from models import utils as model_utils
    from models.ema import ExponentialMovingAverage
    from sde_lib import RectifiedFlow

    config = get_config()
    config.device = device
    if config.model.fir or config.model.nonlinearity != "swish":
        raise ValueError("Expected the released model's non-FIR, swish architecture")
    with patch("torch.utils.cpp_extension.load", return_value=None):
        from models import ncsnpp  # Registers NCSN++ without compiling unused extensions.

    count, batch_size = (PAIR_BATCH_SIZE, 4) if smoke else (PAIR_COUNT, BATCH_SIZE)
    pair_path = output / "pairs.pt"
    if not pair_path.exists() and any((output / name / "checkpoint.pth").exists() for name, _ in CONDITIONS):
        raise FileNotFoundError(f"Restore the original shared pair cache before resuming: {pair_path}")
    model, _ = load_model(checkpoint, config, model_utils, ExponentialMovingAverage)
    initial_ema = {key: tensor.to("cpu", copy=True) for key, tensor in model.state_dict().items()}
    flow = RectifiedFlow()
    pairs, pair_sha = shared_pairs(pair_path, model, flow, device, count)
    if smoke:
        eval_config = get_eval_config()
        eval_config.device = device

    for name, fraction in CONDITIONS:
        model.load_state_dict(initial_ema)
        directory = output / name
        directory.mkdir(exist_ok=True)
        path = directory / "checkpoint.pth"
        metadata = {"mode": "smoke" if smoke else "h3", "fraction": fraction, "batch_size": batch_size,
                    "release_sha256": RELEASE_SHA, "pairs_sha256": pair_sha, "gpu": gpu,
                    "optimizer": config.optim.to_dict(), "ema_decay": config.model.ema_rate,
                    "seeds": {"order": ORDER_SEED, "time": TIME_SEED, "dropout": DROPOUT_SEED}}
        if smoke:
            first = directory / "step-1.pth"
            train_condition(model, pairs, config, losses, ExponentialMovingAverage, metadata, first, 1)
            verify_evaluator(first, 1, eval_config, model_utils, ExponentialMovingAverage)
            model.load_state_dict(initial_ema)
            train_condition(model, pairs, config, losses, ExponentialMovingAverage, metadata, path, 2,
                            resume_from=first)
            verify_evaluator(path, 2, eval_config, model_utils, ExponentialMovingAverage)
        else:
            train_condition(model, pairs, config, losses, ExponentialMovingAverage, metadata, path, UPDATES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="released undistilled 2-RF checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="run directory, reused to resume full training")
    parser.add_argument("--smoke", action="store_true", help="save, reload, and verify two updates per condition")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one CUDA device with CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if not re.search(r"\bRTX 4090\b", gpu):
        parser.error(f"H3 requires an RTX 4090. Found {gpu}")
    if args.smoke and args.output.exists():
        parser.error("Use a new output directory for the smoke test")

    args.output.mkdir(parents=True, exist_ok=not args.smoke)
    directory_fd = os.open(args.output, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another trainer is using {args.output}")
        run(args.checkpoint, args.output, device, gpu, args.smoke)
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    main()
