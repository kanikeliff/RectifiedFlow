"""Run the registered one-step CIFAR-10 FID comparison with shared noise."""
import argparse
import csv
import hashlib
import json
import platform
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw

IMAGE_GENERATION = Path(__file__).resolve().parents[2] / "ImageGeneration"
GRID_SEEDS = (101, 211, 307, 401, 503, 601, 701, 809)
NOISE_SEEDS = (3101, 3102)
SHAPE = (3, 32, 32)
RELEASE_SHA = "5236ba9b681a81745f248bbc06506b29fd086dbcca6f159a3e859fbeb8ce36c1"
STATS_SHA = "6cf5b3e232ae7c62bff94c78345476806be7ecff8b8ce67a4c9ddee0fb9d612b"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def gaussian(seed, count):
    return torch.randn((count, *SHAPE), generator=torch.Generator().manual_seed(seed),
                       dtype=torch.float32)


def load_model(path, config, model_utils, ema_class):
    model = model_utils.create_model(config)
    # Official-format training checkpoints are trusted local files and can
    # contain NumPy optimizer scalars that the restricted loader cannot read.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    ema = ema_class(model.parameters(), decay=config.model.ema_rate)
    ema.load_state_dict(saved["ema"])
    params = list(model.parameters())
    if len(params) != len(ema.shadow_params) or any(
            p.shape != shadow.shape for p, shadow in zip(params, ema.shadow_params)):
        raise ValueError(f"EMA parameter layout differs from the model in {path}")
    ema.copy_to(params)
    return model.eval(), int(saved["step"])


def generate(model, noise, batch_size, config, sde, inverse, sampling):
    for batch in noise.split(batch_size):
        sampler = sampling.get_rectified_flow_sampler(sde, batch.shape, inverse, config.device)
        samples, calls = sampler(model, z=batch.to(config.device))
        if calls != 1 or not torch.isfinite(samples).all().item():
            raise ValueError("Expected finite images from exactly one Euler evaluation")
        yield np.clip(samples.permute(0, 2, 3, 1).cpu().numpy() * 255., 0, 255).astype(np.uint8)


def draw_grid(path, rows):
    left, tile, header = 127, 68, 22
    image = Image.new("RGB", (left + len(GRID_SEEDS) * tile, header + len(rows) * tile), "white")
    draw = ImageDraw.Draw(image)
    for idx, seed in enumerate(GRID_SEEDS):
        draw.text((left + idx * tile + 4, 4), str(seed), fill="black")
    titles = {"original": "Original checkpoint", "standard": "Standard fine-tune", "allocated": "f* fine-tune"}
    for row, (name, images) in enumerate(rows.items()):
        y = header + row * tile
        draw.text((4, y + 20), titles[name], fill="black")
        for idx, sample in enumerate(images):
            resized = Image.fromarray(sample).resize((64, 64), Image.Resampling.NEAREST)
            image.paste(resized, (left + idx * tile, y))
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--standard", type=Path)
    parser.add_argument("--allocated", type=Path)
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Original checkpoint only, features only, at most 32 images")
    args = parser.parse_args()
    if args.count < 2 or args.batch_size < 1:
        parser.error("Use at least two images and a positive batch size")
    if args.smoke:
        if args.standard or args.allocated or args.fraction is not None or args.count > 32:
            parser.error("Smoke evaluates only the released checkpoint on at most 32 images")
        paths = {"original": args.original}
        seeds = NOISE_SEEDS[:1]
    else:
        if args.fraction == 0.:
            print("no t=0 fraction to transfer")
            return
        if args.fraction not in (.25, .5, .75, 1.) or not args.standard or not args.allocated:
            parser.error("Provide both fine-tuned checkpoints and the registered winning fraction")
        if not torch.cuda.is_available():
            parser.error("H3 evaluation requires CUDA. Use --smoke for the CPU feature check.")
        paths = {"original": args.original, "standard": args.standard, "allocated": args.allocated}
        seeds = NOISE_SEEDS
    identities = {name: {"path": str(path), "sha256": digest(path)} for name, path in paths.items()}
    if identities["original"]["sha256"] != RELEASE_SHA or digest(args.stats) != STATS_SHA:
        raise ValueError("Use the registered release checkpoint and reference features")

    sys.path.insert(0, str(IMAGE_GENERATION))
    import datasets
    import evaluation
    import jax
    import sampling
    import sde_lib
    import tensorflow as tf
    import tensorflow_gan as tfgan
    from configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config
    from models import utils as model_utils
    from models.ema import ExponentialMovingAverage

    config = get_config()
    config.device = torch.device("cpu" if args.smoke else "cuda:0")
    if args.smoke:
        torch.set_num_threads(4)
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        with patch("torch.utils.cpp_extension.load", return_value=None):
            from models import ncsnpp
    else:
        if torch.cuda.device_count() != 1:
            parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
        from models import ncsnpp
    if jax.local_device_count() != 1:
        parser.error("The original feature pipeline must see one JAX device for this run")
    sde = sde_lib.RectifiedFlow(use_ode_sampler="euler", sample_N=1, noise_scale=1., sigma_var=0.)
    inverse = datasets.get_data_inverse_scaler(config)
    inception = evaluation.get_inception_model(inceptionv3=False)
    with np.load(args.stats, allow_pickle=False) as archive:
        real = archive["pool_3"]
    if real.shape != (50_000, 2048) or not np.isfinite(real).all():
        raise ValueError("Expected finite released reference pool_3 with shape [50000, 2048]")

    args.output.mkdir(parents=True, exist_ok=False)
    grid_noise = torch.cat([gaussian(seed, 1) for seed in GRID_SEEDS])
    noise_paths = {}
    for seed in seeds:
        path = args.output / f"noise-{seed}.pt"
        torch.save(gaussian(seed, args.count), path)
        noise_paths[seed] = path
    rows, grid = [], {}
    for name, path in paths.items():
        model, step = load_model(path, config, model_utils, ExponentialMovingAverage)
        identities[name]["checkpoint_step"] = step
        grid[name] = np.concatenate(list(generate(model, grid_noise, args.batch_size, config,
                                                  sde, inverse, sampling)))
        for seed, noise_path in noise_paths.items():
            noise = torch.load(noise_path, map_location="cpu", weights_only=True)
            pools = [evaluation.run_inception_distributed(images, inception, inceptionv3=False)["pool_3"].numpy()
                     for images in generate(model, noise, args.batch_size, config, sde, inverse, sampling)]
            features = np.concatenate(pools)
            if features.shape != (args.count, 2048) or not np.isfinite(features).all():
                raise ValueError("Expected one finite 2,048-dimensional pool_3 vector per image")
            fid = None if args.smoke else float(
                tfgan.eval.frechet_classifier_distance_from_activations(real, features).numpy())
            if fid is not None and not np.isfinite(fid):
                raise ValueError(f"TF-GAN returned nonfinite FID for {name}, noise seed {seed}")
            rows.append(dict(checkpoint=name, seed=seed, n=args.count, nfe=1, fid=fid,
                             feature_shape=list(features.shape)))
            print(rows[-1], flush=True)
        del model

    decisions = None
    if not args.smoke:
        by_key = {(r["checkpoint"], r["seed"]): r["fid"] for r in rows}
        differences = {s: by_key["allocated", s] - by_key["standard", s] for s in seeds}
        wins = sum(d < 0 for d in differences.values())
        decisions = {"allocated_minus_standard": differences,
                     "decision": ("Not supported", "Partial", "Supported")[wins]}
    metadata = dict(label="smoke" if args.smoke else "H3", fraction=args.fraction, image_count=args.count,
                    noise_seeds=seeds, batch_size=args.batch_size, grid_seeds=GRID_SEEDS, checkpoints=identities,
                    noise={s: {"path": str(p), "sha256": digest(p)} for s, p in noise_paths.items()},
                    reference={"path": str(args.stats), "sha256": STATS_SHA}, feature_model=evaluation.INCEPTION_TFHUB,
                    device=str(config.device), platform=platform.platform(),
                    gpu=None if args.smoke else torch.cuda.get_device_name(), tensorflow=tf.__version__,
                    torch=str(torch.__version__), command=shlex.join([sys.executable, "-m",
                        "experiments.allocation_sweep.cifar_eval", *sys.argv[1:]]))
    for name, data in (("config", metadata), ("metrics", dict(rows=rows, h3=decisions))):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not args.smoke:
        with (args.output / "fid.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, ["checkpoint", "seed", "n", "nfe", "fid"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    draw_grid(args.output / "grid.png", grid)


if __name__ == "__main__":
    main()
