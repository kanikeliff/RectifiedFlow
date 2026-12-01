# CIFAR-10 H3 timing pilot

The batch-128 pilot ran on an NVIDIA GeForce RTX 4090 Laptop GPU under WSL2 with PyTorch `2.10.0+cu126`. Each stage had one untimed warmup batch or update. The fine-tunes started from the released undistilled 2-RF EMA at checkpoint step 300,001. [Saved timing report](cifar_timing_batch128.json)

| Stage | Batch size | Timed work | Seconds | Throughput |
| --- | ---: | ---: | ---: | ---: |
| Reflow, 20 Euler steps | 16 | 128 pairs | 6.569 | 19.487 pairs/s |
| Fine-tune, uniform | 128 | 2 updates | 1.387 | 1.442 updates/s |
| Fine-tune, 75% at time zero | 128 | 2 updates | 1.358 | 1.473 updates/s |
| One-step generation and `pool_3` extraction | 16 | 32 images | 0.928 | 34.498 images/s |

TensorFlow `2.15.1` extracted features on the CPU. The image rate covers generation and feature extraction. The fine-tune rates are based on two timed updates each, so they are suitable for rough runtime estimates.

At these rates, the approved budget projects to about 7 minutes for the shared 8,192-pair cache, 46 minutes for both 2,000-update fine-tunes, and 29 minutes to generate and extract features for 60,000 images across three checkpoints and two seeds. This is roughly 82 minutes of measured work, plus checkpoint and cache I/O, startup, and the FID calculation. [Approved budgets](../../experiments/allocation_sweep/PREREGISTRATION.md#approved-h3-budget)
