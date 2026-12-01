"""Evaluate saved two-moons students on the registered shared inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from toy_2d.check_1rf import load_velocity
from toy_2d.euler import sample_euler
from toy_2d.eval_initial_time import endpoint_rmse
from toy_2d.eval_sw1 import sliced_w1

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "toy_2d/runs"
FRACTIONS = (0., .25, .5, .75, 1.)
SEEDS = tuple(range(2001, 2011))
STEPS = (1, 2, 5, 20)
TIMES = (0., .25, .5, .75)
PILOT_COMMIT = "6d074a1"
TEACHER_ID = "sha256:6db789799fd329ad1108dff476044da5c090599868eff818514e81b60d675d8d"
FIELDS = ("fraction", "seed", "steps", "sw1", "rmse", "n_starts", "checkpoint_path", "git_commit", "label")


def checkpoints(root, label, fractions=FRACTIONS, seeds=SEEDS):
    if label == "pilot":
        paths = [(0., 42, root / "2rf"), (.25, 42, root / "2rf_initial")]
    else:
        paths = [(f, seed, root / f"frac-{f:.2f}" / f"seed-{seed}")
                 for f in fractions for seed in seeds]
    result = []
    for fraction, seed, directory in paths:
        path = directory / "checkpoint.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing student checkpoint: {path}")
        if label == "pilot":
            commit = PILOT_COMMIT
        else:
            config = json.loads((directory / "config.json").read_text())
            expected = dict(fraction=fraction, seed=seed, t0_count=int(256 * fraction),
                            batch_size=256, updates=3000, teacher_id=TEACHER_ID)
            for key, value in expected.items():
                if config.get(key) != value:
                    raise ValueError(f"{directory}/config.json: expected {key}={value!r}")
            commit = config.get("git_commit", "")
            if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
                raise ValueError(f"{directory}/config.json: expected a full Git SHA")
        result.append((fraction, seed, path, commit))
    return result


def fixed_inputs(device):
    path = RUNS / "1rf/checkpoint.pt"
    identity = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    if identity != TEACHER_ID:
        raise ValueError("Frozen teacher checksum differs from the output contract")
    with np.load(RUNS / "data/eval.npz", allow_pickle=False) as archive:
        starts = torch.from_numpy(archive["x0"]).to(device)
        reference = archive["x1"]
    if starts.shape != (2048, 2) or reference.shape != (2048, 2):
        raise ValueError("Expected 2,048 paired evaluation rows")
    teacher, _ = load_velocity(path)
    targets = sample_euler(teacher.to(device), starts, 200)
    return starts, reference, targets


@torch.no_grad()
def evaluate_model(model, starts, reference, targets, steps):
    rows, one_step = [], None
    teacher = targets.cpu().numpy()
    for budget in steps:
        generated = sample_euler(model, starts, budget).cpu().numpy()
        if not np.isfinite(generated).all():
            raise ValueError("Student generated nonfinite endpoints")
        rows.append(dict(steps=budget, sw1=sliced_w1(generated, reference),
                         rmse=endpoint_rmse(generated, teacher), n_starts=len(starts)))
        if budget == 1:
            one_step = generated[:200]
    errors = []
    for time in TIMES:
        t = starts.new_full((len(starts), 1), time)
        error = model((1 - t) * starts + t * targets, t) - (targets - starts)
        errors.append(error.norm(dim=1).mean().item())
    if not np.isfinite(errors).all():
        raise ValueError("Student generated nonfinite velocity errors")
    return rows, one_step, errors


def evaluate(root, output, label, device, steps=STEPS, fractions=FRACTIONS, seeds=SEEDS):
    if not steps or len(set(steps)) != len(steps) or min(steps) < 1:
        raise ValueError("Step counts must be distinct positive integers")
    paths = checkpoints(root, label, fractions, seeds)
    starts, reference, targets = fixed_inputs(device)
    rows, extras = [], {"starts": starts[:200].cpu().numpy(), "reference": reference[:200],
                        "times": np.array(TIMES)}
    for fraction, seed, path, commit in paths:
        model, settings = load_velocity(path)
        if settings["model"]["width"] != 128:
            raise ValueError(f"{path}: expected a 128-unit model")
        metrics, preview, errors = evaluate_model(model.to(device), starts, reference, targets, steps)
        for row in metrics:
            rows.append(dict(fraction=f"{fraction:.2f}", seed=seed, **row, checkpoint_path=str(path),
                             git_commit=commit, label=label))
        key = f"{fraction:.2f}_{seed}"
        extras[f"velocity_{key}"] = errors
        if preview is not None:
            extras[f"endpoints_{key}"] = preview
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output.with_suffix(".npz"), **extras)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", choices=("confirmatory", "pilot", "smoke"), default="confirmatory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(2)
    evaluate(args.checkpoint_root, args.output, args.label, device, args.steps)


if __name__ == "__main__":
    main()
