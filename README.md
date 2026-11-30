# Can a better first move improve one-step Rectified Flow?

**Berkay Aydın and Elif Kanık**
CS 436/536 · Introduction to Machine Learning · Binghamton University

A flow model can generate a sample by taking several small steps and updating its direction along the way. If it gets only one step, its first prediction determines where it lands. Our final project asks whether practicing that first prediction more often during training improves one-step generation.

[Original paper](https://arxiv.org/abs/2209.03003) · [Authors’ repository](https://github.com/gnobitab/RectifiedFlow) · [Our implementation](toy_2d/) · [Evaluation results](toy_2d/runs/metrics/)

## What is the two-moons experiment?

Each input is a random point in a plane. Thousands of inputs drawn from a standard Gaussian distribution form a cloud around the origin. Our target distribution has a different shape: its points lie along two crescent-shaped arcs. A generated sample is one point. When we plot many generated samples together, we want them to fill both crescents and leave the gap between them relatively empty.

We chose this task because we can see where the points land and measure two things separately: how well the whole cloud matches the target, and how closely each point follows the mapping learned by the first model.

## Hypothesis and design

**Hypothesis.** At the same training budget, assigning 25% of each batch to the start of the motion will give 2-Rectified Flow a lower one-step sliced Wasserstein-1 distance to the target moons than standard 2-Rectified Flow.

1. **Train the first model (1-RF).** We paired 8,192 Gaussian starts with independently sampled target points. Given a position and a time along the line joining a pair, a small neural network learned to predict the displacement from start to target.
2. **Build the reflow training pairs.** We froze 1-RF and used it as a teacher. From each training start, we followed its predictions for 200 small Euler steps and saved the endpoint. Each start stayed paired with its own teacher endpoint.
3. **Change one training setting.** Both second models (2-RF) learned from those same pairs. Standard 2-RF drew all 256 training times per batch uniformly. Our modified version set 64 times to exactly zero and kept the other 192 random draws. Time zero means the beginning of a point’s trip. We chose it because one-step Euler queries the model only there.
4. **Evaluate on shared inputs.** Both versions used the same architecture, optimizer, 3,000 updates, 2,048 held-out starts, and independent two-moons reference. We compared 1, 2, 5, and 20 Euler steps across five paired training seeds. We reran the complete 2D experiment on one MacBook Pro CPU.

## Results

These are the main run’s results (seeds 42 and 43). **SW1** measures how closely the generated cloud matches the target distribution. **Teacher-endpoint RMSE** measures how far each point lands from the teacher’s endpoint for that same start. Lower values are better in all four columns.

| Euler steps | Standard SW1 | Modified SW1 | Standard teacher RMSE | Modified teacher RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 1  | 0.0814 | 0.0716 | 0.0771 | 0.0406 |
| 2  | 0.0734 | 0.0733 | 0.0298 | 0.0244 |
| 5  | 0.0731 | 0.0745 | 0.0172 | 0.0169 |
| 20 | 0.0734 | 0.0754 | 0.0183 | 0.0202 |

**At one step**, the modified model improved both measures in all five paired runs. The mean reductions were 0.0058 in SW1 and 0.0294 in teacher-endpoint RMSE. **At twenty steps**, SW1 improved in three of five runs, while teacher-endpoint error increased in all five. The straightness score did not improve in any pair. For this dataset and teacher, the evidence supports giving the first move extra training weight when the sampling budget is one step.

[Main comparison](toy_2d/runs/metrics/initial_time.json) · [Five-seed results](toy_2d/runs/metrics/initial_time_seeds.json) · [1-RF and standard 2-RF baseline](toy_2d/runs/metrics/sw1.json)

## CIFAR-10 checkpoint evaluation

We also checked the paper’s one-step result on real images using the authors’ released checkpoints. On an RTX 4090 Laptop GPU, we generated 2,048 CIFAR-10 images per checkpoint. One-step Fréchet Inception Distance (FID) fell from 381.24 for 1-RF to 24.75 for standard 2-RF. The paper reports 378 and 12.21, respectively. We reproduced the ordering. Our evaluation did not isolate the reason for the numerical gap. The 25% time-zero change was tested in the separate two-moons experiment.

## Reproduce the 2D runs

Run from the repository root on the `elif/initial-time-evaluation` branch. Our Mac CPU rerun used Python 3.14.4. The scripts write checkpoints, metrics, and figures under `toy_2d/runs/`, so use a fresh clone to keep previous outputs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 numpy==2.5.5 scikit-learn==1.9.1 matplotlib==3.11.2
export MPLBACKEND=Agg

python toy_2d/make_data.py
python -m toy_2d.train_1rf
python -m toy_2d.check_1rf

python -m toy_2d.train_2rf
python -m toy_2d.train_2rf --initial-time-fraction 0.25 --output toy_2d/runs/2rf_initial

python -m toy_2d.eval_sw1
python -m toy_2d.eval_straightness
python -m toy_2d.eval_initial_time
python -m toy_2d.seed_sweep
python -m toy_2d.make_figures
```

The checkpoint check should print `PASS`. Standard training reports `0` explicit time-zero rows per batch, and modified training reports `64`. The seed sweep prints the change in each metric and the number of paired runs that improved.

## Team contributions

- **Berkay Aydın ([@Berkayaydinn](https://github.com/Berkayaydinn))** implemented the data generator, velocity network and loss, Euler sampler, 1-RF baseline, and time-zero training option. He evaluated the CIFAR-10 checkpoints and reran the complete 2D experiment on his MacBook Pro.
- **Elif Kanık ([@kanikeliff](https://github.com/kanikeliff))** implemented the checkpoint check, teacher-pair generation and 2-RF training, distribution and trajectory metrics, evaluation figures, and paired seed sweep. She compared the standard and modified models across sampling budgets.

---

## Original Rectified Flow README

# Rectified Flow

This is the official implementation of ICLR2023 Spotlight paper 
## [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) 
by *Xingchao Liu, Chengyue Gong, Qiang Liu* from UT Austin

## InstaFlow

Rectified Flow can be applied to Stable Diffusion and make it a one-step generator. See [here](https://github.com/gnobitab/InstaFlow)

## Introduction

Rectified Flow is a novel method for learning transport maps between two distributions $\pi_0$ and $\pi_1$, by connecting **straight paths** between the samples and learning an ODE model.

Then, by a **reflow** operation, we iteratively straighten the ODE trajectories to eventually achieve **one-step** generation, with higher diversity than GAN and better FID than fast diffusion models.

An introductory website can be found [here](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html) and the main idea is illustrated in the following figure:

![](github_misc/intro_two_gauss.png)

Rectified Flow can be applied to both generative modeling and unsupervised domain transfer, as shown in the following figure:

![](github_misc/intro_rf.jpeg)

For a more thorough inspection on the theoretical properties and its relationship to optimal transport, please refer to [Rectified Flow: A Marginal Preserving Approach to Optimal Transport](https://arxiv.org/abs/2209.14577)

## Interactive Colab notebooks
We provide interactive tutorials with Colab notebooks to walk you through the whole pipeline of Rectified Flow. We provide two versions with different velocity models, [neural network version](https://colab.research.google.com/drive/1CyUP5xbA3pjH55HDWOA8vRgk2EEyEl_P?usp=sharing) and [non-parametric version](https://colab.research.google.com/drive/1g8Fm_S4BqrDaG2eHI3sDulBD3WbK2D_V?usp=sharing)

## Image Generation

The code for image generation is in `./ImageGeneration`. Run the following command first

```
cd ./ImageGeneration
```

### Dependencies
The following instructions has been tested on a Lambda Labs "1x A100 (40 GB SXM4)" instance, i.e. `gpu_1x_a100_sxm4` and Ubuntu 20.04.2(Driver Version: 495.29.05, CUDA Version: 11.5, CuDNN Version: 8.1.0).
We suggest to use Anaconda.

Run the following commands to install the dependencies:
```
conda create -n rectflow python=3.8
conda activate rectflow
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install tensorflow==2.9.0 tensorflow-probability==0.12.2 tensorflow-gan==2.0.0 tensorflow-datasets==4.6.0
pip install jax==0.3.4 jaxlib==0.3.2
pip install numpy==1.21.6 ninja==1.11.1 matplotlib==3.7.0 ml_collections==0.1.1
```

### Train 1-Rectified Flow
Run the following command to train a 1-Rectified Flow from scratch

```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_ddpmpp.py --eval_folder eval --mode train --workdir ./logs/1_rectified_flow
```

* ```--config``` The configuration file for this run.

* ```--eval_folder``` The generated images and other files for each evaluation during training will be stroed in ```./workdir/eval_folder```. In this command, it is ```./logs/1_rectified_flow/eval/```

* ```---mode``` Mode selection for ```main.py```. Select from ```train```, ```eval``` and ```reflow```.

### Sampling and Evaluation

We follow the evaluation pipeline as in [Score SDE](https://github.com/yang-song/score_sde_pytorch). You can download [`cifar10_stats.npz`](https://drive.google.com/file/d/14UB27-Spi8VjZYKST3ZcT8YVhAluiFWI/view?usp=sharing) and save it to `assets/stats/`. 
Then run

```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_ddpmpp.py --eval_folder eval --mode eval --workdir ./logs/1_rectified_flow --config.eval.enable_sampling  --config.eval.batch_size 1024 --config.eval.num_samples 50000 --config.eval.begin_ckpt 2
```

which uses a batch size of 1024 to sample 50000 images, starting from checkpoint-2.pth, and computes the FID and IS.

### Generate Data Pair $(Z_0, Z_1)$ with 1-Rectified Flow

To prepare data for reflow, run the following command
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_generate_data.py  --eval_folder eval --mode reflow --workdir ./logs/tmp --config.reflow.last_flow_ckpt "./logs/1_rectified_flow/checkpoints/checkpoint-10.pth" --config.reflow.data_root "./assets/reflow_data/1_rectified_flow/" --config.reflow.total_number_of_samples 100000 --config.seed 0
```

* ```--config.reflow.last_flow_ckpt``` The checkpoint for data generation.

* ```--config.reflow.data_root``` The location where you would like the generated pairs to be saved. The $(Z_0, Z_1)$ pairs will be saved to ```./data_root/seed/```

* ```--config.reflow.total_number_of_samples``` The total number of pairs you would like to generate

* ```--config.seed``` The random seed. Change random seed to perform data generation in parallel.

For CIFAR10, we suggest to generate at least 1M pairs for reflow.

### Reflow to get 2-Rectified Flow with the Generated Data Pair

After the data pairs are generated, run the following command to train 2-rectified flow

```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_train.py  --eval_folder eval --mode reflow --workdir ./logs/2_rectified_flow --config.reflow.last_flow_ckpt "./logs/1_rectified_flow/checkpoints/checkpoint-10.pth" --config.reflow.data_root "./assets/reflow_data/1_rectified_flow/"
```

This command fine-tunes the checkpoint of 1-Rectified Flow with the data pairs generated in the last step, and save the logs of 2-rectified flow to ```./logs/2_rectified_flow```.
2-Rectified Flow should have a much better performance when using one-step generation $z_1=z_0 + v(z_0, 0)$, as shown in the following figure:

![](github_misc/intro_cifar.png)

To evaluate with step N=1, run
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_ddpmpp.py --eval_folder eval --mode eval --workdir ./logs/2_rectified_flow --config.sampling.use_ode_sampler "euler" --config.sampling.sample_N 1 --config.eval.enable_sampling  --config.eval.batch_size 1024 --config.eval.num_samples 50000 --config.eval.begin_ckpt 2
```
where ```sample_N``` refers to the number of sampling steps.

We can further improve the quality of 2-Rectified Flow in one-step generation with distillation.

### Distill to get one-step 2-Rectified Flow 
Before distillation, we need new data pairs from 2-Rectified Flow. This can be simply done with
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_generate_data.py  --eval_folder eval --mode reflow --workdir ./logs/tmp --config.reflow.last_flow_ckpt "./logs/2_rectified_flow/checkpoints/checkpoint-10.pth" --config.reflow.data_root "./assets/reflow_data/2_rectified_flow/" --config.reflow.total_number_of_samples 100000 --config.seed 0
```

Then we can distill 2-Rectified Flow with
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_distill_k=1.py  --eval_folder eval --mode reflow --workdir ./logs/2_rectified_flow_k=1_distill --config.reflow.last_flow_ckpt "./logs/2_rectified_flow/checkpoints/checkpoint-10.pth" --config.reflow.data_root "./assets/reflow_data/2_rectified_flow/"
```

### Distill to get k-step 2-Rectified Flow (k>1)
Similarly, we can distill 2-Rectified Flow for k-step generation (k>1) with
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_distill_k_g_1.py  --eval_folder eval --mode reflow --config.reflow.reflow_t_schedule 2 --workdir ./logs/2_rectified_flow_k=2_distill --config.reflow.last_flow_ckpt "./logs/2_rectified_flow/checkpoints/checkpoint-10.pth" --config.reflow.data_root "./assets/reflow_data/2_rectified_flow/"
```
Here, we use k=2 as an example. Change ```--config.reflow.reflow_t_schedule``` to accomodate for different k. 

### Reflow and Distillation with Online Data Generation
To save storage space and simplify the training pipeline in reflow, data pairs can also be generated by a teacher model during training, which takes longer training time. To perform reflow with online data generation, run
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_train_online.py --eval_folder eval --mode reflow --workdir ./logs/2_rectified_flow --config.reflow.last_flow_ckpt "./logs/1_rectified_flow/checkpoints/checkpoint-10.pth"
```

Then, to distill 1-Rectified Flow with online data generation, run
```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_reflow_distill_k=1_online.py  --eval_folder eval --mode reflow --workdir ./logs/1_rectified_flow_k=1_distill --config.reflow.last_flow_ckpt "./logs/1_rectified_flow/checkpoints/checkpoint-10.pth"
```

### High-Resolution Generation

We provide code and pre-trained checkpoints for high-resolution generation on four $256 \times 256$ datasets, LSUN Bedroom, LSUN Church, CelebA-HQ and AFHQ-Cat. 

We use CelebA-HQ as an example. To train 1-rectified flow on CelebA-HQ, run
```
python ./main.py --config ./configs/rectified_flow/celeba_hq_pytorch_rf_gaussian.py --eval_folder eval --mode train --workdir ./logs/celebahq
```

To sample images from pre-trained rectified flow, run
```
python ./main.py --config ./configs/rectified_flow/celeba_hq_pytorch_rf_gaussian.py --eval_folder eval --mode eval --workdir ./logs/celebahq --config.eval.enable_figures_only --config.eval.begin_ckpt 10 --config.eval.end_ckpt 10 --config.training.data_dir YOUR_DATA_DIR
``` 

The images will be stored in ```./logs/celebahq/eval/ckpt/figs```

### Pre-trained Checkpoints

As an example, to use pre-trained checkpoints, download the ```checkpoint_8.pth``` from [CIFAR10 1-Rectified Flow](https://drive.google.com/file/d/10aPF5KC30SjVwr6rOnNosStpSGXnELXn/view?usp=sharing), put it in ```./logs/1_rectified_flow/checkpoints/```, then run

```
python ./main.py --config ./configs/rectified_flow/cifar10_rf_gaussian_ddpmpp.py --eval_folder eval --mode eval --workdir ./logs/1_rectified_flow --config.eval.enable_sampling  --config.eval.batch_size 1024 --config.eval.num_samples 50000 --config.eval.begin_ckpt 8
```

The pre-trained checkpoints are listed here:

* [CIFAR10 1-Rectified Flow(FID=2.58)](https://drive.google.com/file/d/10aPF5KC30SjVwr6rOnNosStpSGXnELXn/view?usp=sharing) ([Distilled(FID=6.18)](https://drive.google.com/file/d/15ravhpH39l8OcZmVx5NKaeO0Vwzcuxru/view?usp=sharing))

* [CIFAR10 2-Rectified Flow(FID=3.36)](https://drive.google.com/file/d/16_5l-rUo7vimsGfHziO23KrWWmd9vlPp/view?usp=sharing) ([Distilled(FID=4.85)](https://drive.google.com/file/d/1Tf2SxNuKEnLIOLPupSVM3XQFqUWgfq8M/view?usp=sharing))

* [CIFAR10 3-Rectified Flow(FID=3.96)](https://drive.google.com/file/d/12Mn5nfAwfz4Hcw7AifyhF2AZ4EtEXdu1/view?usp=sharing) ([Distilled(FID=5.21)](https://drive.google.com/file/d/1V4vxb0tZZy8QuNpkCpO5Ion7vnjuVLhh/view?usp=sharing))

* [LSUN Bedroom](https://drive.google.com/file/d/1HUJ95q605YK4sH3yIysk8j3pNXALJi8t/view?usp=sharing)

* [LSUN Church](https://drive.google.com/file/d/1lFG5y492wCTToox9MSTjYWw-WqCJqM5y/view?usp=sharing)

* [CelebA HQ](https://drive.google.com/file/d/1ryhuJGz75S35GEdWDLiq4XFrsbwPdHnF/view?usp=sharing)

* [AFHQ Cat](https://drive.google.com/file/d/1isc4Yl2Tj1ckjfSPCtCLQtZWpBqY5VUy/view?usp=sharing)


## Citation
If you use the code or our work is related to yours, please cite us:
```
@article{liu2022flow,
  title={Flow straight and fast: Learning to generate and transfer data with rectified flow},
  author={Liu, Xingchao and Gong, Chengyue and Liu, Qiang},
  journal={arXiv preprint arXiv:2209.03003},
  year={2022}
}
```

## Thanks
A Large portion of this codebase is built upon [Score SDE](https://github.com/yang-song/score_sde_pytorch).
