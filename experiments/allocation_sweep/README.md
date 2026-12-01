# Allocation sweep output contract

This is the hand-off between Berkay’s two-moons training sweep and the evaluator. The experimental design is in the [preregistration](PREREGISTRATION.md).

## One directory per fraction and seed

The evaluator will take the sweep root as its checkpoint input. Under that root, write exactly one directory for each fraction and training seed:

```text
<root>/
  frac-0.00/
    seed-2001/
      checkpoint.pt
      config.json
    ...
    seed-2010/
      checkpoint.pt
      config.json
  frac-0.25/
  frac-0.50/
  frac-0.75/
  frac-1.00/
```

Use two decimal places in every fraction directory. Each of the five fraction directories contains all ten seeds, 2001–2010. The evaluator will require all 50 checkpoints for the confirmatory sweep and report a missing file by path.

## Student checkpoint and metadata

Save `checkpoint.pt` in the [existing format](../../toy_2d/train_2rf.py), a PyTorch dictionary with `model_state` containing the student’s `state_dict()` and `settings` containing `model.width`. Preserve the existing settings fields if the training code already writes them. The evaluator will load the checkpoint with [`toy_2d.check_1rf.load_velocity`](../../toy_2d/check_1rf.py), which reads on CPU with `weights_only=True`, constructs `VelocityMLP`, and loads its state dict. The evaluator can then move the model to its selected device. Keep metadata within the checkpoint to plain Python values and tensors so the existing loader can read it.

Write a UTF-8 `config.json` beside each checkpoint. Example for `frac-0.25/seed-2001/`:

```json
{
  "fraction": 0.25,
  "seed": 2001,
  "t0_count": 64,
  "updates": 3000,
  "batch_size": 256,
  "teacher_id": "sha256:6db789799fd329ad1108dff476044da5c090599868eff818514e81b60d675d8d",
  "git_commit": "<full Git SHA of the training source>"
}
```

`fraction` and `seed` must agree with the directory. `t0_count` is the number of positions explicitly assigned to zero per batch, in order 0, 64, 128, 192, and 256 across the five fractions. `updates` is the number of completed optimizer updates. `teacher_id` is the SHA-256 of [the frozen teacher checkpoint](../../toy_2d/runs/1rf/checkpoint.pt), prefixed with `sha256:`. Replace the Git SHA placeholder with the commit used to train the student. Use [the existing ordered pair cache](../../toy_2d/runs/reflow/pairs.npz) for every student.

## Shared evaluation inputs

The evaluator will resolve these files relative to the repository, independent of the checkpoint root:

- [`toy_2d/runs/data/eval.npz`](../../toy_2d/runs/data/eval.npz) provides `x0`, the 2,048 shared held-out Gaussian starts, and `x1`, the 2,048 target two-moons points. Load both saved arrays with `allow_pickle=False`. The evaluator uses the target array directly for SW1.
- [`toy_2d/runs/1rf/checkpoint.pt`](../../toy_2d/runs/1rf/checkpoint.pt) provides the frozen teacher. Evaluate it at 200 uniform Euler steps from the held-out `x0` in the archived row order. Use those endpoints for teacher-endpoint RMSE and the exploratory velocity-error plot.

The evaluator will reuse the starts and references for all students and the registered budgets of 1, 2, 5, and 20 uniform Euler steps. The evaluation label belongs to the evaluation run. The original pilot checkpoint directories are historical inputs and can retain their existing format.
