"""Compare standard 2-RF with 2-RF trained with extra t=0 examples.

Both models start from the same held-out Gaussian points. We report:
  * SW1 to the two-moons reference at 1, 2, 5, and 20 Euler steps
  * paired endpoint RMSE to the frozen 1-RF teacher (200 Euler steps)

Run from the repository root, after both 2-RF runs:
    python -m toy_2d.eval_initial_time
"""
import numpy as np
import torch

from .check_1rf import load_velocity
from .euler import sample_euler
from .eval_sw1 import sliced_w1
from .train_1rf import EULER_STEPS
from .train_2rf import RUNS, TEACHER_STEPS

STANDARD_DIR = RUNS / "2rf"
MODIFIED_DIR = RUNS / "2rf_initial"


def without_fraction(settings):
    """Copy of the checkpoint settings without initial_time_fraction."""
    training = {k: v for k, v in settings["training"].items() if k != "initial_time_fraction"}
    return {**settings, "training": training}


def check_matching_settings(standard, modified):
    fraction_std = standard["training"].get("initial_time_fraction", 0.0)
    fraction_mod = modified["training"].get("initial_time_fraction", 0.0)
    if fraction_std != 0.0:
        raise RuntimeError(f"Standard 2-RF should use fraction 0, found {fraction_std}.")
    if fraction_mod <= 0.0:
        raise RuntimeError("Modified 2-RF was trained without extra t=0 examples.")

    a, b = without_fraction(standard), without_fraction(modified)
    differing = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if differing:
        raise RuntimeError(f"Settings differ beyond initial_time_fraction: {differing}")
    return fraction_mod


def load_eval_outputs(run_dir):
    with np.load(run_dir / "eval_outputs.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def endpoint_rmse(a, b):
    """Root mean squared L2 distance between row-matched endpoints."""
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def main():
    torch.set_num_threads(2)
    standard, standard_settings = load_velocity(STANDARD_DIR / "checkpoint.pt")
    modified, modified_settings = load_velocity(MODIFIED_DIR / "checkpoint.pt")
    fraction = check_matching_settings(standard_settings, modified_settings)
    batch_size = modified_settings["training"]["batch_size"]
    print(f"Settings match apart from initial_time_fraction = {fraction} "
          f"({int(batch_size * fraction)} of {batch_size} rows at t=0).")

    out_std = load_eval_outputs(STANDARD_DIR)
    out_mod = load_eval_outputs(MODIFIED_DIR)
    if not np.array_equal(out_std["x0"], out_mod["x0"]):
        raise RuntimeError("The two runs used different held-out Gaussian starts.")
    if not np.array_equal(out_std["reference_x1"], out_mod["reference_x1"]):
        raise RuntimeError("The two runs used different two-moons references.")
    x0, reference = out_std["x0"], out_std["reference_x1"]
    print(f"Shared held-out starts and reference: {len(x0)} points each.")

    # Re-sample from the checkpoints so the numbers do not depend on saved files alone.
    x0_torch = torch.from_numpy(x0)
    endpoints = {"standard": {}, "modified": {}}
    for steps in EULER_STEPS:
        for name, model, saved in (("standard", standard, out_std),
                                   ("modified", modified, out_mod)):
            z = sample_euler(model, x0_torch, steps).numpy()
            gap = np.abs(z - saved[f"euler_{steps:02d}"]).max()
            if gap > 1e-5:
                raise RuntimeError(f"{name} {steps}-step samples differ from saved outputs by {gap:.2e}.")
            endpoints[name][steps] = z

    teacher, _ = load_velocity(RUNS / "1rf" / "checkpoint.pt")
    teacher_end = sample_euler(teacher, x0_torch, TEACHER_STEPS).numpy()

    print(f"\nSW1 to two-moons reference (lower is better; negative change = improvement)")
    print(f"{'steps':>5} | {'standard':>9} | {'modified':>9} | {'mod - std':>10}")
    for steps in EULER_STEPS:
        s = sliced_w1(endpoints["standard"][steps], reference)
        m = sliced_w1(endpoints["modified"][steps], reference)
        print(f"{steps:>5} | {s:9.4f} | {m:9.4f} | {m - s:+10.4f}")

    print(f"\nEndpoint RMSE to the 1-RF teacher at {TEACHER_STEPS} steps, same starts "
          f"(lower is better)")
    print(f"{'steps':>5} | {'standard':>9} | {'modified':>9} | {'mod - std':>10}")
    for steps in EULER_STEPS:
        s = endpoint_rmse(endpoints["standard"][steps], teacher_end)
        m = endpoint_rmse(endpoints["modified"][steps], teacher_end)
        print(f"{steps:>5} | {s:9.4f} | {m:9.4f} | {m - s:+10.4f}")


if __name__ == "__main__":
    main()
