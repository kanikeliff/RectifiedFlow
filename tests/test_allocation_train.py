import json
import subprocess
import sys

import pytest
import torch

from experiments.allocation_sweep import evaluate, train_sweep
from toy_2d import rectified_flow, seed_sweep

CONDITIONS = ((0.00, 0), (0.25, 64), (0.50, 128), (0.75, 192), (1.00, 256))


@pytest.fixture(scope="module", autouse=True)
def training_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def pairs():
    starts = torch.arange(1024, dtype=torch.float32).reshape(-1, 2) / 1024
    return starts, starts.flip(0)


def test_matched_initialization_and_draws(monkeypatch, pairs):
    loss = rectified_flow.velocity_loss
    uniform_draw = torch.rand
    initial_weights, batches, raw_times = [], [], []

    def record_uniform(*args, **kwargs):
        result = uniform_draw(*args, **kwargs)
        raw_times.append(result.clone())
        return result

    def record_batch(model, x0, x1, times):
        if not batches:
            initial_weights.append([p.detach().clone() for p in model.parameters()])
        batches.append((x0.clone(), x1.clone(), times.clone()))
        return loss(model, x0, x1, times)

    monkeypatch.setattr(torch, "rand", record_uniform)
    monkeypatch.setattr(rectified_flow, "velocity_loss", record_batch)

    for seed, fraction, expected_zeros in [(2001, *c) for c in CONDITIONS] + [(2002, 0.0, 0)]:
        batches.clear()
        raw_times.clear()
        settings = {"width": 128, "seed": seed}
        training = dict(updates=3, batch_size=256, lr=0.001, seed=seed, initial_time_fraction=fraction)
        train_sweep.train_student(pairs, settings, training, "cpu")
        assert len(batches) == len(raw_times) == 3

        # Reproduce the original draws independently, including the overwritten positions.
        generator = torch.Generator().manual_seed(seed)
        for (x0, x1, times), raw in zip(batches, raw_times):
            indices = torch.randint(len(pairs[0]), (256,), generator=generator)
            expected = uniform_draw((256, 1), generator=generator)
            assert torch.equal(x0, pairs[0][indices])
            assert torch.equal(x1, pairs[1][indices])
            assert torch.equal(raw, expected)
            expected[:expected_zeros] = 0
            assert torch.equal(times, expected)
            assert torch.count_nonzero(times == 0).item() == expected_zeros

    first, *matched, different = initial_weights
    for weights in matched:
        assert all(torch.equal(a, b) for a, b in zip(first, weights, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(first, different, strict=True))


def test_sampling_matches_pilot_at_25_percent(monkeypatch, pairs):
    loss = rectified_flow.velocity_loss
    traces = []

    def record_batch(model, x0, x1, times):
        traces.append((x0.clone(), x1.clone(), times.clone()))
        return loss(model, x0, x1, times)

    monkeypatch.setattr(rectified_flow, "velocity_loss", record_batch)
    pilot, _ = seed_sweep.train(*pairs, 42, 43, 0.25, 3)
    sweep = train_sweep.train_student(
        pairs, {"width": 128, "seed": 42},
        dict(updates=3, batch_size=256, lr=0.001, seed=43, initial_time_fraction=0.25), "cpu",
    )
    assert len(traces) == 6
    for pilot_batch, sweep_batch in zip(traces[:3], traces[3:], strict=True):
        assert all(torch.equal(a, b) for a, b in zip(pilot_batch, sweep_batch, strict=True))
        assert torch.count_nonzero(pilot_batch[2] == 0).item() == 64
    for key, value in pilot.state_dict().items():
        assert torch.equal(value, sweep.state_dict()[key])


def test_tiny_sweep_checkpoint_and_config(tmp_path, monkeypatch):
    run_sweep = train_sweep.run_sweep

    def run_two_updates(root, seeds, device):
        run_sweep(root, seeds, device, updates=2)

    monkeypatch.setattr(train_sweep, "run_sweep", run_two_updates)
    monkeypatch.setattr(sys, "argv", [
        "train_sweep", "--checkpoint-root", str(tmp_path), "--seed", "2001", "--device", "cpu",
    ])
    train_sweep.main()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=train_sweep.ROOT, text=True,
    ).strip()
    assert train_sweep.SEEDS == evaluate.SEEDS == tuple(range(2001, 2011))
    assert set(tmp_path.glob("*/*/*")) == {
        tmp_path / f"frac-{fraction:.2f}/seed-2001" / filename
        for fraction, _ in CONDITIONS
        for filename in ("config.json", "checkpoint.pt")
    }
    for fraction, count in CONDITIONS:
        directory = tmp_path / f"frac-{fraction:.2f}/seed-2001"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assert config == {
            "fraction": fraction, "seed": 2001, "t0_count": count,
            "updates": 2, "batch_size": 256, "teacher_id": evaluate.TEACHER_ID,
            "git_commit": commit,
        }
        model, settings = evaluate.load_velocity(directory / "checkpoint.pt")
        assert settings["model"] == {"width": 128, "seed": 2001}
        assert settings["training"] == {
            "seed": 2001, "updates": 2, "batch_size": 256, "lr": 0.001,
            "initial_time_fraction": fraction,
        }
        with torch.no_grad():
            velocity = model(torch.zeros((3, 2)), torch.zeros((3, 1)))
        assert velocity.shape == (3, 2) and torch.isfinite(velocity).all()


def test_resume_skips_complete_and_retrains_incomplete(tmp_path, monkeypatch):
    train_sweep.run_sweep(tmp_path, (2001,), "cpu", updates=1)
    missing_config = tmp_path / "frac-0.25/seed-2001/config.json"
    corrupt_checkpoint = tmp_path / "frac-0.75/seed-2001/checkpoint.pt"
    missing_config.unlink()
    corrupt_checkpoint.write_bytes(b"incomplete checkpoint")

    train_student = train_sweep.train_student
    retrained = []

    def record_training(pairs, model_settings, training, device):
        retrained.append(training["initial_time_fraction"])
        return train_student(pairs, model_settings, training, device)

    monkeypatch.setattr(train_sweep, "train_student", record_training)
    train_sweep.run_sweep(tmp_path, (2001,), "cpu", updates=1)
    assert retrained == [0.25, 0.75]
    assert missing_config.is_file()
    evaluate.load_velocity(corrupt_checkpoint)
