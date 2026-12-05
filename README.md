# How Much Should Rectified Flow Train at Time Zero?

**Berkay Aydın and Elif Kanık**

CS 436/536 | Introduction to Machine Learning | Binghamton University

## Research question

How much training should a rectified flow model allocate to the starting time when the number of generation steps is fixed?

We investigate whether assigning a fixed fraction of training examples to time zero improves one-step generation without changing the model architecture, training budget, or inference step count.

- [Original paper](https://arxiv.org/abs/2209.03003)
- [Original implementation](https://github.com/gnobitab/RectifiedFlow)
- [Experimental protocol](experiments/allocation_sweep/PREREGISTRATION.md)
- [Historical pilot experiment](docs/PILOT_README.md)
- [Two-moons results](results/allocation_sweep/summary.md)
- [CIFAR-10 results](results/cifar10/)

## Our contribution

Standard reflow samples training times uniformly. Our implementation assigns a fixed fraction of each minibatch to the starting time while retaining uniform sampling for the remaining examples.

We compare five fractions: 0%, 25%, 50%, 75%, and 100%.

The architecture, teacher pairs, optimizer, and number of training updates remain unchanged within each matched comparison.

The primary implementation change is in
[toy_2d/rectified_flow.py](toy_2d/rectified_flow.py).

## Two-moons experiments

We trained 50 student models using five allocation fractions and ten matched training seeds (2001-2010).

Each student used:

- 8,192 fixed teacher pairs
- 3,000 optimizer updates
- Batch size 256
- Adam with learning rate 0.001
- 2,048 shared held-out Gaussian starts
- Euler sampling at 1, 2, 5, and 20 steps

Our primary metric is sliced Wasserstein-1 distance (SW1) to the target distribution. Teacher-endpoint RMSE is a secondary metric.

### Mean SW1 across ten seeds

Lower values are better.

| Time-zero fraction | 1 step | 2 steps | 5 steps | 20 steps |
|---|---:|---:|---:|---:|
| 0% | 0.0777 | **0.0742** | **0.0751** | **0.0757** |
| 25% | 0.0742 | 0.0744 | 0.0756 | 0.0765 |
| 50% | 0.0736 | 0.0747 | 0.0761 | 0.0771 |
| 75% | **0.0721** | 0.0746 | 0.0763 | 0.0774 |
| 100% | 0.0731 | 0.0750 | 0.0856 | 0.0920 |

![Allocation sweep](results/allocation_sweep/fig_main.png)

### Hypothesis decisions

We used 10,000 paired bootstrap resamples to estimate 95% confidence intervals.

| Test | Mean paired difference | 95% CI | Decision |
|---|---:|---|---|
| Pilot replication | -0.003445 | [-0.005298, -0.001598] | Replicated |
| H1: 100% vs 0%, one step | -0.004562 | [-0.007660, -0.001731] | Partially supported |
| H2: 100% vs 50%, twenty steps | 0.014843 | [0.010834, 0.018516] | Supported |

The 75% fraction produced the lowest observed mean one-step SW1. Uniform training performed best at the other three tested budgets.

![Velocity error analysis](results/allocation_sweep/fig_velocity.png)

## Original checkpoint evaluation

Using the original authors' released CIFAR-10 checkpoints, our initial evaluation on an RTX 4090 Laptop GPU produced the following one-step FID values.

| Model | Original paper | Our evaluation (2,048 images) |
|---|---:|---:|
| 1-RF | 378 | 381.24 |
| 2-RF | 12.21 | 24.75 |

With 10,000 images per evaluation seed, the released 2-RF checkpoint achieved a mean FID of 14.141.

These experiments evaluate released checkpoints rather than reproduce the original training from scratch. Differences in sample counts and evaluation settings limit direct numerical comparisons with the paper.

## CIFAR-10 transfer experiment

We transferred the 75% allocation selected on two moons to the released undistilled CIFAR-10 2-RF checkpoint.

Both conditions used identical initial EMA weights, 8,192 shared reflow pairs, batch size 128, and 2,000 Adam updates on an RTX 4090 Laptop GPU.

The allocated condition assigned 96 of 128 examples to native time 0.001, corresponding to the sampler's starting time.

Each checkpoint was evaluated at one Euler step using 10,000 images per noise seed (3101 and 3102).

### Results

| Model | First training run | Training repeat |
|---|---:|---:|
| Released 2-RF | 14.141 | 14.141 |
| Standard fine-tune | 11.318 | 11.224 |
| 75% fine-tune | **9.568** | **9.560** |
| FID reduction vs standard | **15.5%** | **14.8%** |

H3 was supported in the registered experiment. The exploratory repeat used new training seeds and produced a similar improvement.

- [Registered FID results](results/cifar10/fid.csv)
- [Training-repeat FID results](results/cifar10/fid_repeat.csv)

![Generated CIFAR-10 samples](results/cifar10/grid.png)

## Reproduction and source files

Run the following commands from the repository root in a compatible Python environment with the required dependencies installed.

To regenerate the two-moons statistical analysis from the saved results:

```bash
python -m experiments.allocation_sweep.analyze \
  results/allocation_sweep/confirmatory.csv \
  --output results/allocation_sweep
```

The following files contain the training and evaluation implementations:

- [Two-moons training sweep](experiments/allocation_sweep/train_sweep.py)
- [Two-moons evaluation](experiments/allocation_sweep/evaluate.py)
- [Bootstrap analysis](experiments/allocation_sweep/analyze.py)
- [CIFAR-10 fine-tuning](experiments/allocation_sweep/cifar_train.py)
- [CIFAR-10 FID evaluation](experiments/allocation_sweep/cifar_eval.py)
- [Checkpoint and output contract](experiments/allocation_sweep/README.md)

The experimental protocol records the training settings, evaluation settings, decision rules, and shared inputs. Large CIFAR checkpoints are not included in this repository.

## Team contributions

### Berkay Aydın

GitHub: [Berkayaydinn](https://github.com/Berkayaydinn)

- Implemented the data generator, velocity network, loss, Euler sampler, and 1-RF baseline.
- Implemented time-zero training and the allocation sweep training pipeline.
- Added training tests, CIFAR timing experiments, and resumable CIFAR fine-tuning.
- Evaluated released CIFAR checkpoints and recorded the final CIFAR experiment results.

### Elif Kanık

GitHub: [kanikeliff](https://github.com/kanikeliff)

- Implemented teacher-pair generation, checkpoint validation, and 2-RF training.
- Implemented distribution and trajectory metrics, evaluation figures, and paired seed experiments.
- Added the preregistration, allocation sweep evaluation, statistical analysis, and plots.
- Implemented the CIFAR-10 one-step FID evaluation pipeline.

## Conclusion and limitations

The best observed allocation depends on the number of generation steps. Giving the starting time extra training weight improved one-step generation in our experiments, while uniform training remained preferable for larger tested step budgets.

The CIFAR-10 improvement was observed in two paired training runs. These results do not establish that 75% is universally optimal. Further datasets, allocation fractions, and independent training repeats are needed.

## Acknowledgments

This project extends the original Rectified Flow implementation by Xingchao Liu, Chengyue Gong, and Qiang Liu (ICLR 2023).

Original repository:
https://github.com/gnobitab/RectifiedFlow

The earlier project documentation and upstream README are preserved in [docs/PILOT_README.md](docs/PILOT_README.md).
