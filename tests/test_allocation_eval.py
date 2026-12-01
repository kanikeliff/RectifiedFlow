import csv
import itertools
import json

import numpy as np
import pytest
import torch

from experiments.allocation_sweep import analyze, evaluate
from toy_2d.euler import sample_euler


@pytest.mark.parametrize("steps", evaluate.STEPS)
def test_euler_time_grid_and_endpoint(steps):
    states, times = [], []

    def velocity(x, t):
        states.append(x.clone())
        times.append(t.clone())
        return (1 + t).expand_as(x)

    starts = torch.zeros((2, 2), dtype=torch.float64)
    final = sample_euler(velocity, starts, steps)
    assert len(times) == steps
    for k, time in enumerate(times):
        torch.testing.assert_close(time, torch.full_like(time, k / steps))
        next_state = [*states, final][k + 1]
        torch.testing.assert_close(next_state - states[k], (1 + time).expand_as(starts) / steps)
    torch.testing.assert_close(final, torch.full_like(final, 1 + (steps - 1) / (2 * steps)))


def test_sw1_and_rmse():
    target = np.array([[0., 0.], [1., 1.]])
    assert evaluate.sliced_w1(target, target) == pytest.approx(0)
    shift = evaluate.sliced_w1(target + 1, target)
    assert shift > 0
    assert evaluate.sliced_w1(target + 2, target) == pytest.approx(2 * shift)
    assert evaluate.endpoint_rmse(target, target + [[3., 4.], [0., 0.]]) == pytest.approx(np.sqrt(12.5))


def test_csv_product_missing_checkpoint_and_determinism(tmp_path, monkeypatch):
    fractions, seeds = (0., .25), (2001, 2002)
    combinations = list(itertools.product(fractions, seeds))
    checkpoint = evaluate.RUNS / "2rf/checkpoint.pt"
    for fraction, seed in combinations:
        directory = tmp_path / f"frac-{fraction:.2f}/seed-{seed}"
        directory.mkdir(parents=True)
        (directory / "checkpoint.pt").write_bytes(checkpoint.read_bytes())
        (directory / "config.json").write_text(json.dumps(dict(
            fraction=fraction, seed=seed, t0_count=int(256 * fraction), updates=3000, batch_size=256,
            teacher_id=evaluate.TEACHER_ID, git_commit="a" * 40)))
    x = torch.arange(12, dtype=torch.float32).reshape(6, 2) / 10
    monkeypatch.setattr(evaluate, "fixed_inputs", lambda _: (x, x.numpy() + 1, x + 1))
    output = tmp_path / "results.csv"
    first = evaluate.evaluate(tmp_path, output, "smoke", "cpu", evaluate.STEPS, fractions, seeds)
    first_bytes = output.read_bytes()
    second = evaluate.evaluate(tmp_path, output, "smoke", "cpu", evaluate.STEPS, fractions, seeds)
    assert first == second
    assert output.read_bytes() == first_bytes
    with output.open() as file:
        data = list(csv.DictReader(file))
    assert {row["label"] for row in data} == {"smoke"}
    keys = {(float(row["fraction"]), int(row["seed"]), int(row["steps"])) for row in data}
    assert keys == set(itertools.product(fractions, seeds, evaluate.STEPS))
    assert len(keys) == len(data) == len(first) == 16
    (tmp_path / "frac-0.25/seed-2002/checkpoint.pt").unlink()
    with pytest.raises(FileNotFoundError, match="frac-0.25/seed-2002/checkpoint.pt"):
        evaluate.evaluate(tmp_path, output, "smoke", "cpu", evaluate.STEPS, fractions, seeds)
    assert output.read_bytes() == first_bytes


def test_bootstrap():
    differences = np.arange(-5, 5, dtype=float)
    interval = analyze.bootstrap(differences)
    assert interval == analyze.bootstrap(differences)
    assert interval[0] < differences.mean() < interval[1]


@pytest.mark.parametrize(("name", "ci", "means", "expected"), [
    ("Pilot replication", [-2, -1], [], "Replicated"),
    ("Pilot replication", [-2, 0], [], "Not replicated"),
    ("H1", [-2, -1], [5, 4, 3, 2, 1], "Supported"),
    ("H1", [-2, -1], [5, 4, 3, 3, 1], "Partial"),
    ("H1", [-2, 0], [5, 4, 3, 2, 1], "Not supported"),
    ("H1", [1, 2], [5, 4, 3, 2, 1], "Not supported"),
    ("H2", [1, 2], [], "Supported"),
    ("H2", [-2, -1], [], "Rejected"),
    ("H2", [0, 1], [], "Not supported (inconclusive)"),
])
def test_decisions(name, ci, means, expected):
    assert analyze.decision(name, ci, means) == expected



def test_confirmatory_plots_from_synthetic_fixture(tmp_path):
    fractions, seeds, steps = evaluate.FRACTIONS, evaluate.SEEDS, evaluate.STEPS
    keys = list(itertools.product(fractions, seeds, steps))
    data = {(f, seed, step): (2 - f if step == 1 else 1 + f, .5)
            for f, seed, step in keys}
    summary = analyze.summarize(data, "confirmatory", fractions, seeds, steps)
    assert summary["comparisons"]["H1"]["decision"] == "Supported"
    assert summary["comparisons"]["H2"]["decision"] == "Supported"
    assert summary["best"][1]["fraction"] == 1.
    points = np.zeros((200, 2))
    extra = dict(reference=points, times=evaluate.TIMES)
    for f in fractions:
        for seed in seeds:
            extra[f"velocity_{f:.2f}_{seed}"] = np.arange(4)
    extra[f"endpoints_0.00_{seeds[0]}"] = points
    extra[f"endpoints_1.00_{seeds[0]}"] = points
    analyze.plot(tmp_path, data, summary, fractions, seeds, steps, extra)
    analyze.write_summary(tmp_path, summary)
    assert {p.name for p in tmp_path.iterdir()} == {
        "fig_main.png", "fig_paired.png", "fig_scatter.png", "fig_velocity.png",
        "summary.md", "summary.json",
    }
