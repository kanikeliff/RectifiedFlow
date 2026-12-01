# Preregistration for allocating training to time zero

## Research question

If a rectified flow model will be used with a given number of Euler steps, how much of its training should be spent exactly at the starting time `t=0`?

## Fixed two-moons design

| Item | Setting | Source |
| --- | --- | --- |
| Frozen teacher | Existing 1-RF checkpoint, initialization seed 42 and training seed 43 | [Teacher settings and loader](../../toy_2d/train_1rf.py), [saved checkpoint](../../toy_2d/runs/1rf/checkpoint.pt) |
| Student training pairs | All 8,192 rows in the existing cache. Each row pairs a training Gaussian start with the frozen teacher’s 200-step Euler endpoint. | [Reflow configuration](../../toy_2d/runs/reflow/settings.json), [pair cache](../../toy_2d/runs/reflow/pairs.npz), [pair generation](../../toy_2d/train_2rf.py) |
| Student architecture | `VelocityMLP`, with two spatial coordinates and scalar time as inputs, two 128-unit SiLU hidden layers, and two velocity outputs | [Architecture and objective](../../toy_2d/rectified_flow.py), [recorded width](../../toy_2d/runs/metrics/initial_time_seeds.json) |
| Optimization | Adam, learning rate 0.001, 3,000 updates, batch size 256. Use the existing mean squared velocity loss against the teacher displacement along the linear interpolant. | [Optimizer and loss](../../toy_2d/rectified_flow.py), [training defaults](../../toy_2d/train_1rf.py) |
| Held-out starts | The 2,048 saved Gaussian points in `eval.npz["x0"]`, generated with seed 201. Use the same array for every model and budget. | [Evaluation data](../../toy_2d/runs/data/eval.npz), [data settings](../../toy_2d/runs/data/settings.json) |
| Target reference | The 2,048 saved two-moons points in `eval.npz["x1"]`, generated with `make_moons` seed 202 and noise 0.05. These match the original pilot’s `reference_x1` array exactly. | [Data generator](../../toy_2d/make_data.py), [pilot evaluation archive](../../toy_2d/runs/1rf/eval_outputs.npz) |
| SW1 projections | 512 unit-normalized Gaussian directions, NumPy projection seed 0, shared across all evaluations | [SW1 implementation](../../toy_2d/eval_sw1.py) |

The five fractions `f ∈ {0.00, 0.25, 0.50, 0.75, 1.00}` assign exactly 0, 64, 128, 192, or 256 positions per batch to `t=0`, respectively. To follow the existing implementation, sample pair indices with replacement, draw uniform times for all 256 positions, then overwrite the first `256f` positions with zero. The other positions retain their original draws. Within each seed, initialize all five students identically and reuse the same pair indices and underlying time draws in the same order. The allocation fraction is the only change between conditions. [Existing time sampling](../../toy_2d/rectified_flow.py)

Train ten matched groups with seeds 2001–2010 inclusive. Within each group, use its seed for model initialization and to seed the separate generator used by the existing minibatch-and-time sampling procedure, resetting both for each fraction. The historical pilot compared `f=0.00` with `f=0.25` for five initialization and batch/time seed pairs (42, 43), (1, 2), (3, 4), (5, 6), and (7, 8). Its one-step SW1 and teacher-endpoint RMSE both fell in all five pairs. Label these runs `pilot` and exclude them from the confirmatory analysis. [Pilot settings and results](../../toy_2d/runs/metrics/initial_time_seeds.json)

## Evaluation and statistics

Evaluate every student at 1, 2, 5, and 20 uniform Euler steps. With `N` steps, make exactly `N` velocity calls at `k/N` for `k = 0, …, N−1`, each with update length `1/N`. The primary metric is SW1 to the saved target reference. The secondary metric is teacher-endpoint RMSE, the square root of the mean squared Euclidean distance to the frozen teacher’s 200-step endpoints from the same held-out starts. Lower values are better for both metrics. [Euler sampler](../../toy_2d/euler.py) · [Endpoint RMSE](../../toy_2d/eval_initial_time.py)

For each registered contrast, compute the paired SW1 difference `A − B` within each of the ten confirmatory seeds. Report the per-seed differences, number of seeds with `A < B`, exact ties, mean difference, and a 95% percentile bootstrap confidence interval. For each contrast, use NumPy seed 0 to draw 10,000 resamples of ten paired differences with replacement. Use the 2.5th and 97.5th percentiles of the resampled means. An interval touching zero includes zero. Report RMSE in a secondary table. Use SW1 for the decisions and slides.

## Hypotheses and decision rules

| Test | Registered SW1 contrast | Decision |
| --- | --- | --- |
| Pilot replication | `f=0.25` minus `f=0.00`, at 1 step | **Replicated** if the entire CI is below zero. Otherwise, **Not replicated**. |
| H1. Increasing the time-zero fraction lowers one-step SW1. | `f=1.00` minus `f=0.00`, at 1 step | **Supported** if the entire CI is below zero and mean one-step SW1 strictly decreases at every adjacent fraction. **Partial** if the entire CI is below zero but any adjacent mean is flat or increases. **Not supported** if the CI includes zero or is entirely above zero. |
| H2. Allocating all training to time zero is worse than allocating half at 20 steps. | `f=1.00` minus `f=0.50`, at 20 steps | **Supported** if the entire CI is above zero. **Rejected** if the entire CI is below zero. **Not supported (inconclusive)** if the CI includes zero. |

For each tested budget (1, 2, 5, and 20 steps), report the fraction with the lowest mean SW1 across the ten confirmatory seeds. Report any exact ties and designate the smaller tied fraction if a single choice is needed. Limit the rule to these budgets and this two-moons setup.

The three registered two-moons tests (pilot replication, H1, and H2) are reported without multiple-comparison correction.

## Exploratory analyses (not used for decisions)

- Report SW1 and teacher-endpoint RMSE at 2 and 5 steps.
- Report teacher-endpoint RMSE for all fractions and budgets in a secondary table.
- For each fraction, plot the mean Euclidean velocity error `||v(x_t, t) − (x1 − x0)||₂` at `t = 0, 0.25, 0.5, 0.75`. Use the same held-out Gaussian starts `x0` and their row-matched frozen teacher 200-step endpoints `x1`, with `x_t = (1 − t)x0 + tx1`. Average across the held-out starts within each seed and show the mean across seeds.
- Report the best fraction by mean SW1 at each budget. This descriptive rule does not enter the two-moons hypothesis decisions. Its one-step choice is also the prespecified input to H3.

## H3. Transfer to CIFAR-10

Select `f*` as the fraction with the lowest confirmatory mean one-step SW1, using the smaller fraction in an exact tie. Make this selection before any CIFAR-10 fine-tuning. If `f*=0.00`, skip H3 and report “no t=0 fraction to transfer.”

On the RTX 4090, run two fine-tunes starting from the [released undistilled CIFAR-10 2-RF checkpoint](https://drive.google.com/file/d/16_5l-rUo7vimsGfHziO23KrWWmd9vlPp/view). Use (a) standard time sampling and (b) fraction `f*` at `t=0`. Keep the starting checkpoint, update count, learning rate, batch size, data order seed, and hardware identical. Only the fraction differs. Fix the update count using Berkay’s timing pilot and record it in this file alongside the official 5,000-update warmup before fine-tuning. If the update count is smaller than 5,000, both conditions train entirely within warmup. Record the realized learning rate, batch size, data order seed, and hardware at the same time.

**Shared reflow training data.** Generate and cache pairs `(z0, x1)` once. Draw `z0` from the official standard Gaussian prior and obtain `x1` by integrating the released undistilled 2-RF checkpoint’s EMA velocity forward with the official 20-step uniform Euler ODE, as used by online reflow. Store the centered endpoint before image postprocessing. Fix and record the pair count from Berkay’s timing pilot before fine-tuning. Both conditions use the identical pair cache with the same minibatch indices in the same order. Both use the official L2 velocity objective. With `f*=1.00`, condition (b) corresponds to the paper’s one-step distillation setup with the L2 objective. [Official pair generation, lines 208–216](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/run_lib_reflow.py#L208-L216) · [Euler and Gaussian prior, lines 75–104](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/sde_lib.py#L75-L104) · [L2 objective, lines 103–114](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/losses.py#L103-L114)

**Time definition.** The official one-step sampler queries the initial Gaussian state at logical time zero. Its native time is `t = eps = 0.001` and its model label is `float32(0.001) * 999`, which evaluates to `0.999000072479248` in PyTorch float32. Condition (b) must assign native time `0.001` to its designated positions, reuse that same native time for the official training interpolant, and pass the label formed by the same float32 multiplication by 999. Condition (a) and the remaining positions in (b) use the official uniform reflow draw `t = U * (1 − 0.001) + 0.001`, where `U` is uniform on `[0, 1)`, followed by the same label scaling. [One-step conditioning, lines 88–94](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/sampling.py#L88-L94) · [Training epsilon, line 55](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/losses.py#L55) · [Training schedule, interpolant, and label, lines 88–108](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/losses.py#L88-L108)

**Weights and optimizer.** Initialize the model weights of both fine-tunes from the released checkpoint’s saved EMA weights. Start a fresh Adam optimizer in each condition with base learning rate `2e-4`, betas `(0.9, 0.999)`, epsilon `1e-8`, zero weight decay, 5,000-update linear warmup, and gradient norm clipping at 1. Initialize fresh EMA shadows from those same released EMA weights, with decay `0.9999` and the official update-count adjustment. Update EMA after each optimizer step. For FID, use the final EMA weights of each fine-tune and the released checkpoint’s saved EMA for the original-model row. [Released EMA loading, lines 69–75](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/run_lib_reflow.py#L69-L75) · [Optimizer defaults, lines 65–73](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/configs/default_cifar10_configs.py#L65-L73) · [Optimizer implementation, lines 26–50](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/losses.py#L26-L50) · [EMA decay, line 55](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/configs/rectified_flow/cifar10_rf_gaussian_reflow_train.py#L55) · [EMA update rule, lines 15–51](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/models/ema.py#L15-L51) · [Evaluation weight selection, line 294](https://github.com/kanikeliff/RectifiedFlow/blob/40876cc/ImageGeneration/run_lib.py#L294)

Evaluate the original checkpoint and both fine-tunes at one Euler step with the same saved initial Gaussian tensor within each of two noise seeds (3101 and 3102). Fix the image count per checkpoint per seed from the timing pilot before evaluation, with a target of at least 10,000, and record it here. Reuse the official centered inverse scaler, uint8 image conversion, TFHub Inception `pool_3` features, TF-GAN FID, and the released CIFAR-10 reference `pool_3` features. The earlier report records the one-step comparison on 2,048 images per checkpoint. Its exact noise seeds and batch size were not recorded in the checked-in report. [Earlier evaluation](../../README.md#cifar-10-checkpoint-evaluation) · [FID pipeline](../../ImageGeneration/run_lib.py) · [Feature extraction](../../ImageGeneration/evaluation.py) · [Reference features](https://drive.google.com/file/d/14UB27-Spi8VjZYKST3ZcT8YVhAluiFWI/view)

H3 is **Supported** if FID(b) is lower than FID(a) on both noise seeds, **Partial** if it is lower on one, and **Not supported** if it is lower on neither. An exact tie is not an improvement. Use the original checkpoint for context. This comparison uses one fine-tune per condition, so agreement across the two noise seeds provides limited evidence about transfer.

## Changes after registration

### Approved H3 budget

The confirmatory two-moons sweep selected `f*=0.75` at one Euler step. The two CIFAR-10 conditions are standard uniform sampling and 75% allocation to logical time zero, with 96 of 128 positions assigned native time `0.001` per allocated batch. [Two-moons results](../../results/allocation_sweep/summary.md#best-fraction-by-mean-sw1)

| Item | Approved setting |
| --- | --- |
| Hardware | One NVIDIA GeForce RTX 4090 Laptop GPU in WSL2 |
| Shared reflow cache | 8,192 ordered pairs from the released undistilled 2-RF EMA using 20 Euler steps, generation batch size 16, Gaussian seed 42 |
| Fine-tuning | 2,000 optimizer updates per condition, batch size 128, minibatch order seed 43, time seed 44, dropout seed 45 |
| Learning rate | Adam base rate `2e-4`, with the registered 5,000-update linear warmup. The first update uses `0` and the final update uses `7.996e-5` under the official zero-based schedule. |
| One-step evaluation | 10,000 images per checkpoint per seed, using the original checkpoint and both final EMAs, with shared Gaussian starts within each of seeds 3101 and 3102 |

The budget was set after the batch-128 timing pilot and before the final fine-tunes. [Timing pilot](../../results/allocation_sweep/cifar_timing.md)
