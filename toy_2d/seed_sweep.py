"""Repeat the standard vs time-zero 2-RF comparison over several training seeds.

Every seed pair trains both variants on the same reflow pairs with the same
initialization and batch/time seeds, so each comparison is paired. The first
pair (42, 43) is the main run and must reproduce runs/metrics/initial_time.json.

Run from the repository root, after train_2rf and eval_initial_time:
    python -m toy_2d.seed_sweep
"""
import argparse
import json
import platform

import numpy as np
import torch

from .check_1rf import load_velocity
from .euler import sample_euler
from .eval_initial_time import endpoint_rmse
from .eval_straightness import FINE_STEPS, straightness
from .eval_sw1 import SW_DIRECTIONS, SW_SEED, sliced_w1
from .rectified_flow import VelocityMLP, fit_velocity
from .train_1rf import EULER_STEPS, MODEL_SEED, MODEL_WIDTH, TRAINING
from .train_2rf import RUNS, TEACHER_STEPS

SEED_PAIRS = [(MODEL_SEED, TRAINING["seed"]), (1, 2), (3, 4), (5, 6), (7, 8)]
OUTPUT = RUNS / "metrics" / "initial_time_seeds.json"


def evaluate(model, x0, reference, teacher_end):
    model.eval()
    metrics = {}
    for steps in EULER_STEPS:
        z = sample_euler(model, x0, steps).numpy()
        metrics[f"sw1_{steps:02d}"] = sliced_w1(z, reference)
        metrics[f"rmse_{steps:02d}"] = endpoint_rmse(z, teacher_end)
    s, rel, _ = straightness(model, x0, FINE_STEPS)
    metrics["S"], metrics["S_relative"] = s, rel
    return metrics


def train(x0, x1, init_seed, batch_seed, fraction, updates):
    torch.manual_seed(init_seed)
    model = VelocityMLP(width=MODEL_WIDTH)
    training = {**TRAINING, "updates": updates, "seed": batch_seed,
                "initial_time_fraction": fraction}
    losses = fit_velocity(model, x0, x1, **training)
    if not np.isfinite(losses).all():
        raise RuntimeError("Training produced a non-finite loss.")
    return model, float(np.mean(losses[-100:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--seeds", type=int, default=len(SEED_PAIRS),
                        help=f"number of seed pairs to run (max {len(SEED_PAIRS)})")
    parser.add_argument("--updates", type=int, default=TRAINING["updates"],
                        help="training updates per model; change only for a quick smoke test")
    args = parser.parse_args()
    pairs = SEED_PAIRS[:args.seeds]

    torch.set_num_threads(2)
    with np.load(RUNS / "reflow" / "pairs.npz", allow_pickle=False) as data:
        x0_train, x1_train = torch.from_numpy(data["x0"]), torch.from_numpy(data["x1"])
    with np.load(RUNS / "1rf" / "eval_outputs.npz", allow_pickle=False) as data:
        x0, reference = torch.from_numpy(data["x0"]), data["reference_x1"]
    teacher, _ = load_velocity(RUNS / "1rf" / "checkpoint.pt")
    teacher_end = sample_euler(teacher, x0, TEACHER_STEPS).numpy()

    runs = []
    for init_seed, batch_seed in pairs:
        row = {"init_seed": init_seed, "batch_seed": batch_seed}
        for name, fraction in (("standard", 0.0), ("modified", args.fraction)):
            model, loss = train(x0_train, x1_train, init_seed, batch_seed, fraction, args.updates)
            row[name] = {"final_loss": loss, **evaluate(model, x0, reference, teacher_end)}
        row["change"] = {k: row["modified"][k] - row["standard"][k]
                         for k in row["standard"] if k != "final_loss"}
        runs.append(row)
        c = row["change"]
        print(f"seeds ({init_seed:>2}, {batch_seed:>2}): 1-step SW1 {c['sw1_01']:+.4f}, "
              f"1-step RMSE {c['rmse_01']:+.4f}, 20-step SW1 {c['sw1_20']:+.4f}, "
              f"S {c['S']:+.4f}", flush=True)

    # The first pair is the main run: it must match eval_initial_time exactly.
    main_json = RUNS / "metrics" / "initial_time.json"
    if pairs[0] == SEED_PAIRS[0] and args.updates == TRAINING["updates"] and main_json.exists():
        saved = json.loads(main_json.read_text())["per_steps"]
        for r in saved:
            for name in ("standard", "modified"):
                got = runs[0][name][f"sw1_{r['steps']:02d}"]
                if abs(got - r["sw1"][name]) > 1e-6:
                    raise RuntimeError(f"Seed (42, 43) does not reproduce {name} SW1 at "
                                       f"{r['steps']} steps: {got:.6f} vs {r['sw1'][name]:.6f}")
        print("Seed pair (42, 43) reproduces runs/metrics/initial_time.json.")

    keys = list(runs[0]["change"])
    summary = {}
    print(f"\nModified - standard over {len(runs)} seed pairs (negative = improvement)")
    print(f"{'metric':>10} | {'mean':>8} | {'std':>7} | {'min':>8} | {'max':>8} | improved")
    for key in keys:
        values = np.array([r["change"][key] for r in runs])
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary[key] = {"mean": float(values.mean()), "std": std,
                        "min": float(values.min()), "max": float(values.max()),
                        "improved": int((values < 0).sum()), "runs": len(values)}
        m = summary[key]
        print(f"{key:>10} | {m['mean']:+8.4f} | {m['std']:7.4f} | {m['min']:+8.4f} | "
              f"{m['max']:+8.4f} | {m['improved']}/{len(values)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "comparison": "modified 2-RF minus standard 2-RF; negative change = improvement",
        "settings": {
            "initial_time_fraction": args.fraction,
            "t0_rows_per_batch": int(TRAINING["batch_size"] * args.fraction),
            "seed_pairs": [list(p) for p in pairs],
            "training": {**TRAINING, "updates": args.updates},
            "model_width": MODEL_WIDTH,
            "pairs": "toy_2d/runs/reflow/pairs.npz",
            "euler_steps": list(EULER_STEPS),
            "teacher_steps": TEACHER_STEPS,
            "straightness_fine_steps": FINE_STEPS,
            "sw1_directions": SW_DIRECTIONS,
            "sw1_projection_seed": SW_SEED,
            "num_eval_points": len(x0),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
        },
        "runs": runs,
        "summary": summary,
    }, indent=2) + "\n")
    print(f"\nSaved {OUTPUT}")


if __name__ == "__main__":
    main()
