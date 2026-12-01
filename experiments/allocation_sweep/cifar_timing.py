"""Measure throughput for the CIFAR-10 H3 experiment on one CUDA device."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .cifar_eval import (
    IMAGE_GENERATION, NOISE_SEEDS, RELEASE_SHA, SHAPE, STATS_SHA,
    digest, gaussian, generate, load_model,
)

FRACTION = 0.75
REFLOW_STEPS = 20
EPS = 0.001
LABEL_SCALE = 999
PAIR_SEED, ORDER_SEED, TIME_SEED, DROPOUT_SEED = 42, 43, 44, 45


def measure(device, count, unit, work):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = work()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    return result, {unit: count, "seconds": seconds, f"{unit}_per_second": count / seconds}


def time_pairs(model, flow, device, batch_size, batches, warmup):
    torch.manual_seed(PAIR_SEED)
    shape = (batch_size, *SHAPE)

    def pair_batch():
        z0 = flow.get_z0(torch.empty(shape), train=False).to(device)
        return z0.cpu(), flow.euler_ode(z0, model, N=REFLOW_STEPS).cpu()

    for _ in range(warmup):
        pair_batch()

    def cache_pairs():
        starts, endpoints = zip(*(pair_batch() for _ in range(batches)))
        return torch.cat(starts), torch.cat(endpoints)

    pairs, timing = measure(device, batch_size * batches, "pairs", cache_pairs)
    if not all(torch.isfinite(tensor).all().item() for tensor in pairs):
        raise ValueError("Reflow produced nonfinite training pairs")
    return pairs, {**timing, "batch_size": batch_size, "euler_steps": REFLOW_STEPS, "seed": PAIR_SEED}


def native_times(batch_size, fraction, device, generator):
    times = torch.rand(batch_size, device=device, dtype=torch.float32, generator=generator)
    times = times * (1.0 - EPS) + EPS
    times[:int(batch_size * fraction)] = EPS
    return times


def reflow_loss(velocity, z0, endpoints, times):
    t = times[:, None, None, None]
    interpolant = t * endpoints + (1.0 - t) * z0
    errors = velocity(interpolant, times * LABEL_SCALE) - (endpoints - z0)
    return errors.square().flatten(1).mean(dim=1).mean()


def time_updates(model, pairs, config, losses, ema_class, fraction, batch_size, updates, warmup):
    device = config.device
    torch.manual_seed(DROPOUT_SEED)
    order = torch.Generator().manual_seed(ORDER_SEED)
    time_rng = torch.Generator(device=device).manual_seed(TIME_SEED)
    optimizer = losses.get_optimizer(config, model.parameters())
    optimize = losses.optimization_manager(config)
    ema = ema_class(model.parameters(), decay=config.model.ema_rate)
    model.train()

    def update(step):
        indices = torch.randperm(len(pairs[0]), generator=order)[:batch_size]
        z0, endpoints = (tensor[indices].to(device) for tensor in pairs)
        times = native_times(batch_size, fraction, device, time_rng)
        optimizer.zero_grad()
        loss = reflow_loss(model, z0, endpoints, times)
        loss.backward()
        optimize(optimizer, model.parameters(), step=step)
        ema.update(model.parameters())
        return loss.detach()

    warmup_losses = [update(step) for step in range(warmup)]

    def measured_updates():
        return [update(step) for step in range(warmup, warmup + updates)]

    measured_losses, timing = measure(device, updates, "updates", measured_updates)
    model.zero_grad(set_to_none=True)
    if not torch.isfinite(torch.stack(warmup_losses + measured_losses)).all().item():
        raise ValueError(f"Fine-tune pilot produced nonfinite losses at fraction {fraction:.2f}")
    return {**timing, "fraction": fraction, "batch_size": batch_size,
            "t0_count": int(batch_size * fraction)}


def time_features(model, config, flow, inverse, sampling, extract, batch_size, batches, warmup):
    noise = gaussian(NOISE_SEEDS[0], batch_size * (warmup + batches))

    def generate_features(starts):
        for images in generate(model, starts, batch_size, config, flow, inverse, sampling):
            # Materialize the feature batch on the host to include TensorFlow execution.
            pool = extract(images).numpy()
            if pool.shape != (len(images), 2048) or not np.isfinite(pool).all():
                raise ValueError("Expected finite 2,048-dimensional pool_3 features")

    split = warmup * batch_size
    if split:
        generate_features(noise[:split])

    def measured_features():
        generate_features(noise[split:])

    _, timing = measure(config.device, batch_size * batches, "images", measured_features)
    return {**timing, "batch_size": batch_size, "euler_steps": 1, "noise_seed": NOISE_SEEDS[0]}


def validate_inputs(checkpoint, stats):
    if digest(checkpoint) != RELEASE_SHA or digest(stats) != STATS_SHA:
        raise ValueError("Use the registered 2-RF release checkpoint and CIFAR-10 reference stats")
    with np.load(stats, allow_pickle=False) as archive:
        pool = archive["pool_3"]
    if pool.shape != (50_000, 2048) or not np.isfinite(pool).all():
        raise ValueError("Expected finite released reference pool_3 with shape [50000, 2048]")


def load_feature_pipeline():
    # The feature pipeline uses JAX to count shards. Keep CUDA for PyTorch and TensorFlow.
    os.environ["JAX_PLATFORMS"] = "cpu"
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.set_soft_device_placement(True)

    import datasets
    import evaluation
    import jax

    if jax.local_device_count() != 1:
        raise RuntimeError("The FID pipeline requires a single JAX shard")
    inception = evaluation.get_inception_model(inceptionv3=False)

    def extract(images):
        return evaluation.run_inception_distributed(images, inception, inceptionv3=False)["pool_3"]

    return datasets.get_data_inverse_scaler, extract, {
        "tensorflow": tf.__version__, "feature_device": "GPU" if gpus else "CPU",
        "feature_model": evaluation.INCEPTION_TFHUB,
    }


def run(args):
    validate_inputs(args.checkpoint, args.stats)
    sys.path.insert(0, str(IMAGE_GENERATION))
    import losses
    import sampling
    from configs.rectified_flow.cifar10_rf_gaussian_reflow_train import get_config
    from models import utils as model_utils
    from models.ema import ExponentialMovingAverage
    from sde_lib import RectifiedFlow

    config = get_config()
    # This NCSN++ config uses native PyTorch operators. Avoid compiling unused CUDA extensions.
    if config.model.fir or config.model.nonlinearity != "swish":
        raise ValueError("Expected the released model's non-FIR, swish architecture")
    with patch("torch.utils.cpp_extension.load", return_value=None):
        from models import ncsnpp  # Registers NCSN++ for create_model.

    model, step = load_model(args.checkpoint, config, model_utils, ExponentialMovingAverage)
    released = {key: tensor.to("cpu", copy=True) for key, tensor in model.state_dict().items()}
    flow = RectifiedFlow(use_ode_sampler="euler", sample_N=1, noise_scale=1.0, sigma_var=0.0)
    pairs, reflow = time_pairs(model, flow, config.device, args.pair_batch_size, args.pair_batches, args.warmup)
    print("Reflow:", reflow, flush=True)
    fine_tuning = []
    for fraction in (0.0, FRACTION):
        model.load_state_dict(released)
        timing = time_updates(model, pairs, config, losses, ExponentialMovingAverage,
                              fraction, args.train_batch_size, args.train_updates, args.warmup)
        fine_tuning.append(timing)
        print("Fine-tune:", timing, flush=True)

    model.load_state_dict(released)
    del released, pairs
    torch.cuda.empty_cache()
    inverse_scaler, extract, feature_info = load_feature_pipeline()
    features = time_features(model, config, flow, inverse_scaler(config), sampling, extract,
                             args.eval_batch_size, args.eval_batches, args.warmup)
    features.update(feature_info)
    print("One-step generation and FID features:", features, flush=True)
    return {
        "label": "timing_pilot", "fraction": FRACTION, "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(config.device), "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda, "warmup_per_stage": args.warmup,
        "checkpoint": {"path": str(args.checkpoint), "sha256": RELEASE_SHA, "step": step},
        "stats": {"path": str(args.stats), "sha256": STATS_SHA},
        "optimizer": {**config.optim.to_dict(), "beta2": 0.999}, "ema_decay": config.model.ema_rate,
        "train_seeds": {"order": ORDER_SEED, "time": TIME_SEED, "dropout": DROPOUT_SEED},
        "reflow": reflow, "fine_tuning": fine_tuning, "one_step_features": features,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="released undistilled CIFAR-10 2-RF checkpoint")
    parser.add_argument("--stats", required=True, type=Path, help="released CIFAR-10 FID reference .npz")
    parser.add_argument("--output", required=True, type=Path, help="path for the timing report JSON")
    parser.add_argument("--pair-batch-size", type=int, default=16, help="reflow batch size")
    parser.add_argument("--pair-batches", type=int, default=4, help="timed reflow batches")
    parser.add_argument("--train-batch-size", type=int, default=4, help="fine-tune batch size")
    parser.add_argument("--train-updates", type=int, default=20, help="timed updates per condition")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="one-step generation and feature batch size")
    parser.add_argument("--eval-batches", type=int, default=8, help="timed generation and feature batches")
    parser.add_argument("--warmup", type=int, default=2, help="untimed batches or updates before each measurement")
    args = parser.parse_args()
    if min(args.pair_batch_size, args.pair_batches, args.train_batch_size, args.train_updates,
           args.eval_batch_size, args.eval_batches) < 1 or args.warmup < 0:
        parser.error("Use positive batch sizes and measurement counts and a nonnegative warmup")
    if args.train_batch_size % 4 or args.train_batch_size > args.pair_batch_size * args.pair_batches:
        parser.error("Use a train batch size divisible by four and no larger than the measured pair cache")
    for path in (args.checkpoint, args.stats):
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")

    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
