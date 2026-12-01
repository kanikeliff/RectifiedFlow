"""Summarize paired allocation comparisons and plot registered budgets."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import FRACTIONS, SEEDS, STEPS

CONTRASTS = {"Pilot replication": (.25, 0., 1), "H1": (1., 0., 1), "H2": (1., .5, 20)}


def bootstrap(differences):
    values = np.asarray(differences, dtype=float)
    indices = np.random.default_rng(0).integers(len(values), size=(10_000, len(values)))
    return np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()


def decision(test, ci, one_step_means):
    lo, hi = ci
    if test == "Pilot replication":
        return "Replicated" if hi < 0 else "Not replicated"
    if test == "H1":
        if hi >= 0:
            return "Not supported"
        return "Supported" if np.all(np.diff(one_step_means) < 0) else "Partial"
    if test == "H2":
        if lo > 0:
            return "Supported"
        return "Rejected" if hi < 0 else "Not supported (inconclusive)"
    raise ValueError(f"Unknown test: {test}")


def read_metrics(path):
    rows, labels = {}, set()
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (float(row["fraction"]), int(row["seed"]), int(row["steps"]))
            if key in rows:
                raise ValueError(f"Duplicate CSV row: {key}")
            metrics = float(row["sw1"]), float(row["rmse"])
            if not np.isfinite(metrics).all() or int(row["n_starts"]) <= 0:
                raise ValueError(f"Invalid metrics: {key}")
            rows[key] = metrics
            labels.add(row["label"])
    if len(labels) != 1 or not labels <= {"confirmatory", "pilot", "smoke"}:
        raise ValueError("Expected one valid label in the CSV")
    label, = labels
    axes = tuple(tuple(sorted({key[i] for key in rows})) for i in range(3))
    if label == "confirmatory" and axes != (FRACTIONS, SEEDS, STEPS):
        raise ValueError("Confirmatory analysis requires the full registered grid")
    expected = {(f, seed, step) for f in axes[0] for seed in axes[1] for step in axes[2]}
    if set(rows) != expected:
        raise ValueError(f"Incomplete CSV grid. Missing {sorted(expected - rows.keys())}")
    return rows, label, axes


def summarize(rows, label, fractions, seeds, steps):
    means = {step: {f: np.array([rows[f, s, step] for s in seeds]).mean(axis=0).tolist()
                    for f in fractions} for step in steps}
    comparisons = {}
    for name, (a, b, step) in CONTRASTS.items():
        if step not in steps or a not in fractions or b not in fractions:
            continue
        values = np.array([rows[a, s, step][0] - rows[b, s, step][0] for s in seeds])
        ci = bootstrap(values) if label == "confirmatory" else None
        comparisons[name] = dict(a=a, b=b, steps=step, differences=dict(zip(seeds, values.tolist())),
                                 wins=int((values < 0).sum()), ties=int((values == 0).sum()),
                                 mean_difference=float(values.mean()), ci95=ci,
                                 decision=decision(name, ci, [means[1][f][0] for f in fractions])
                                 if ci is not None else "Descriptive only")
    best = {}
    for step, values in means.items():
        minimum = min(m[0] for m in values.values())
        ties = [f for f in fractions if values[f][0] == minimum]
        best[step] = dict(fraction=min(ties), tied_fractions=ties, mean_sw1=minimum)
    return dict(label=label, seeds=seeds, comparisons=comparisons, means=means, best=best)


def plot(output, rows, summary, fractions, seeds, steps, archive):
    label = summary["label"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.5), layout="constrained")
    for ax, step in zip(axes, (1, 20)):
        if step in steps:
            for seed in seeds:
                ax.plot(fractions, [rows[f, seed, step][0] for f in fractions], alpha=.35, lw=.8)
            ax.plot(fractions, [summary["means"][step][f][0] for f in fractions], color="black", lw=2.5)
        ax.set(title=f"{step} {'step' if step == 1 else 'steps'}", xlabel="Fraction at t=0", ylabel="SW1")
    fig.suptitle(label.capitalize())
    fig.savefig(output / "fig_main.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.5), layout="constrained")
    for name, ax in zip(("H1", "H2"), axes):
        result = summary["comparisons"].get(name)
        ax.axhline(0, color="grey", lw=1)
        if result:
            ax.scatter(seeds, list(result["differences"].values()))
            ax.set_xticks(seeds, [str(s) for s in seeds], rotation=45)
        else:
            ax.text(.5, .8, "Contrast unavailable", ha="center", transform=ax.transAxes)
        ax.set(title=name, xlabel="Training seed", ylabel="Paired SW1 difference")
    fig.suptitle(label.capitalize())
    fig.savefig(output / "fig_paired.png", dpi=150)
    plt.close(fig)

    if archive is None:
        return
    seed = seeds[0]
    comparison_fraction = .25 if label == "pilot" else 1.
    endpoint_keys = [f"endpoints_{f:.2f}_{seed}" for f in (0., comparison_fraction)]
    if all(key in archive for key in endpoint_keys):
        fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(9, 3.3), layout="constrained")
        for ax, key, title in zip(axes, [*endpoint_keys, "reference"], ("f=0.00", f"f={comparison_fraction:.2f}", "Target")):
            points = archive[key]
            ax.scatter(points[:, 0], points[:, 1], s=7, alpha=.75)
            ax.set(title=title, aspect="equal")
        fig.suptitle(f"{label.capitalize()} · one step · seed {seed}")
        fig.savefig(output / "fig_scatter.png", dpi=150)
        plt.close(fig)

    velocity_keys = [f"velocity_{f:.2f}_{s}" for f in fractions for s in seeds]
    if all(key in archive for key in velocity_keys):
        fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
        for f in fractions:
            values = [archive[f"velocity_{f:.2f}_{s}"] for s in seeds]
            ax.plot(archive["times"], np.mean(values, axis=0), marker="o", label=f"{f:.2f}")
        ax.set(title=f"{label.capitalize()} · exploratory velocity error", xlabel="Time",
               ylabel="Mean Euclidean velocity error")
        ax.legend(title="Fraction")
        fig.savefig(output / "fig_velocity.png", dpi=150)
        plt.close(fig)


def write_summary(output, summary):
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = [f"# Allocation sweep ({summary['label']})", "",
             "| Contrast | A lower | Ties | Mean A−B | 95% CI | Decision |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for name, item in summary["comparisons"].items():
        ci = "—" if item["ci95"] is None else ", ".join(f"{v:.6f}" for v in item["ci95"])
        lines.append(f"| {name} | {item['wins']} | {item['ties']} | {item['mean_difference']:.6f} | {ci} | {item['decision']} |")
    lines.extend(["", "## Per-seed paired SW1 differences", "",
                  "| Contrast | Training seed | A−B |", "| --- | ---: | ---: |"])
    for name, item in summary["comparisons"].items():
        for seed, difference in item["differences"].items():
            lines.append(f"| {name} | {seed} | {difference:.6f} |")
    lines.extend(["", "## Best fraction by mean SW1", "", "| Euler steps | Fraction | Mean SW1 | Tied minima |",
                  "| ---: | ---: | ---: | --- |"])
    for step, item in summary["best"].items():
        ties = ", ".join(f"{f:.2f}" for f in item["tied_fractions"])
        lines.append(f"| {step} | {item['fraction']:.2f} | {item['mean_sw1']:.6f} | {ties} |")
    lines.extend(["", "## Secondary teacher-endpoint RMSE", "", "| Euler steps | Fraction | Mean RMSE |",
                  "| ---: | ---: | ---: |"])
    for step, values in summary["means"].items():
        for f, (_, rmse) in values.items():
            lines.append(f"| {step} | {f:.2f} | {rmse:.6f} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/allocation_sweep"))
    args = parser.parse_args()
    rows, label, (fractions, seeds, steps) = read_metrics(args.csv)
    summary = summarize(rows, label, fractions, seeds, steps)
    archive = args.csv.with_suffix(".npz")
    args.output.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        with np.load(archive, allow_pickle=False) as extra:
            plot(args.output, rows, summary, fractions, seeds, steps, extra)
    else:
        plot(args.output, rows, summary, fractions, seeds, steps, None)
    write_summary(args.output, summary)


if __name__ == "__main__":
    main()
