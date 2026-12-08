# Deviations and ambiguity resolutions

Every point where the paper (arXiv 2503.24322 v2) is silent, ambiguous or
where we knowingly depart from it. IDs A1–A16 refer to SPEC.md §2.7; D-items
are implementation-level decisions made while coding. Code locations are given
so each choice can be checked.

## Method (NoProp-DT)

| ID | Paper | What we do | Where |
|---|---|---|---|
| A1 | "a fixed cosine noise schedule", no formula | Nichol–Dhariwal cosine (s = 0.008) on the reversed grid u = 1 − t/T; ᾱ clipped to [1e-5, 0.999]. ᾱ = [1e-5, .024, .094, .203, .341, .494, .648, .787, .899, .972, .999] for T = 10. Clip 0.9999 is an ablation key (`mnist-noprop-clip9999-s0`). | `src/noprop/schedule.py` |
| A2 | Loss weight (T/2)·η·(SNR(t) − SNR(t−1)) | Used literally, η = 0.1. Resulting block weights for T = 10: 0.0125, 0.040, 0.076, 0.131, 0.23, 0.43, 0.93, 2.6, 13.0, 482 (= 0.5·η·T·ΔSNR). The last one is set entirely by the clip. Per-block raw and weighted MSE are logged every epoch (`mse_t*`, `wmse_t*`). | `model.noprop_block_loss` |
| A3 | Alg. 1 samples z_t but the loss uses û_θt(z_{t−1}, x) | Block t receives z_{t−1} ~ q(z_{t−1}\|y) = N(√ᾱ_{t−1} u_y, 1 − ᾱ_{t−1}); block 1 thus sees (almost) pure noise. | `model.noprop_block_loss` |
| A4 | CE term on z_T ~ q(z_T\|y) | Fresh z_T ~ q(z_T\|y) every step; CE applied at every block's step (as in Alg. 1), so p̂_out is updated T times per sample per epoch. | same |
| A5 | KL(q(z_0\|y) ‖ N(0, I)) | Closed form ½[ᾱ_0‖u_y‖² + d(−ᾱ_0 − log(1 − ᾱ_0))]; ≈ 1e-4 with ᾱ_0 = 1e-5 (constant for one-hot). | same |
| A6 | "update the parameters for each time step sequentially" | Epoch = for t = 1..T one full shuffled pass (fresh permutation per pass) updating block t. One AdamW per block for θ_t plus one shared AdamW for p̂_out (and W_Embed when learned). Idle blocks get no gradient, no momentum step and no weight decay (tested). | `train.py`, `tests/test_model.py` |
| A7 | v1: "no data augmentation"; v2 silent; normalisation never stated | No augmentation; pixels/255 then per-channel standardisation with training-set mean/std; standard train/test splits; no validation split. | `data.py` |
| A8 | Best vs final epoch not stated | We report the **final** (matched) epoch. Best-epoch test accuracy is also listed in SUMMARY.md but labelled as test-set-selected (optimistic). | `scripts/summarize.py` |
| A9 | "3 seeds and 5 inference runs per seed" | Inference = Eq. 3 with noise (NoProp) / random z_0 (backprop); at "full-eval" epochs (every 5 epochs and the last) 5 test inference runs (seeds 1000(k+1)+r, r = 0..4, identical at every epoch) + 1 train-set run; at other epochs 1 test run (r = 0). We report seed-level mean ± SD (n = 3) and, for comparability, the paper-style SE over 15 values. | `train.evaluate` |
| A10 | BN / dropout at inference | `eval()` mode (BN running stats, no dropout), also for train accuracy. | same |
| A11 | Backprop loss and α init | CE on p̂_out(y\|z_T) only; z_0 ~ N(0, I); α_t = tanh(w_t), w_t initialised to atanh(0.5); one AdamW over all trainable parameters (weight decay also on w_t, BN affine and biases, i.e. PyTorch default). Ablation key with w_t = 0 (`mnist-backprop-alpha0-s0`). | `model.Net.bp_forward` |
| A12 | Prototype = "smallest median distance" | Exact per-class medoid-by-median (L2, standardised pixels). | `data.prototypes` |
| A13 | Posterior head σ | Not implemented; Table 1 uses the softmax head (Eq. 14). | – |
| A14 | dim=20 init | `orthogonal_` when m ≤ d, else N(0, 1/d). | `model.Net` |
| A15 | Train accuracy evaluation | One inference run over the full training set at full-eval epochs. | `train.py` |
| A16 | Seeds | Seeds 0, 1, 2 control init (torch.manual_seed), data order (separate generator 10000+k), training noise and dropout (global torch RNG). | `train.py` |

## Architecture (Fig. 5) — D-items

| ID | Decision | Evidence |
|---|---|---|
| D1 | 3×3 convs **unpadded**; flatten 2048 (MNIST) / 3200 (CIFAR) | One block has 919,946 (MNIST), 1,215,434 (C10), 1,250,084 (C100; 1,229,604 with dim=20) parameters = Table 5 0.92 / 1.22 / 1.25M (1.23M); `tests/test_model.py::test_param_counts_match_table5`. |
| D2 | Image path ends in FC256 → BN with no ReLU; label path FC256-BN-ReLU → [FC256-BN-ReLU-FC256-BN] + skip, no activation after the add | As drawn in Fig. 5. |
| D3 | Block output û = softmax(head logits) · W_Embed | §2.3.2 / Fig. 5. |
| D4 | Every block has its own image encoder (input "broadcast") | §2.3.2; also required by the Table 5 count. |
| D5 | Output layer p̂_out = Linear(d, m) shared, not per block | Eq. 14. |
| D6 | **Backprop baseline: p̂_out initialised to W_Embed (identity for one-hot), bias 0** (`--out_init embed`). NoProp-DT keeps PyTorch's default init. The paper does not state any initialisation. | With PyTorch's default Linear init, the literal baseline (softmax head → convex mixing → Linear → CE) trains into a **dead-class state**: each block's softmax output saturates on a simplex vertex, and a random p̂_out maps only 3–5 of the 10 vertices to distinct classes at init (measured over 10 seeds). On MNIST all three seeds were stuck at 70.7 / 79.2 / 69.6% test accuracy when stopped after 6 / 4 / 3 epochs (`results/mnist/backprop-defaultinit/`). Per-class accuracy was logged only for seed 0 (digits 5, 8, 9 at ≤ 2.3%, the rest ≥ 97.6% at epochs 4–6); for seeds 1–2 (no per-class log) 2 and 3 dead classes are inferred from their accuracies, not measured. The vertex count at init is reproduced by `scripts/check_init_vertices.py` (3–5 distinct classes, seeds 0–9). On the built-in synthetic dataset (seed 0, T = 10; rerun during review with `noprop.train --dataset synthetic --method backprop`) the identity init reaches 99.2% test accuracy after 40 steps and 100% after 44, versus 64.5% after 200 steps for the default init (an earlier uncommitted check gave 55%). This contradicts the paper's 99.46%, so we treat the default-init baseline as a non-informative failure of an unstated detail rather than as the paper's baseline. The default-init runs were stopped and kept as evidence; they are **not** used in any comparison. Prototype-embedding backprop (ablation only) keeps the default init, because W_Embed there is a matrix of standardised images. |

## Training protocol

| ID | Decision |
|---|---|
| P-a | Constant LR 1e-3 (no schedule is given in Table 4), AdamW β = (0.9, 0.999), WD 1e-3, batch 128, last partial batch kept (469 batches/pass on MNIST, 391 on CIFAR). |
| P-b | **Reduced epochs** whenever the 10-hour compute window did not allow the paper's 100 / 150 epochs. The epoch actually reached is stated next to every number. Because the LR is constant, a run stopped at epoch E is an exact prefix of the paper-length run and can be extended from its checkpoint. **Reached so far: MNIST 40 of 100 epochs for all 6 runs (3 seeds × NoProp-DT and backprop), continued from the epoch-20 checkpoints as exact prefixes; the extension to 100 is running.** CIFAR-10 (target 40, then 150 epochs) is queued; the first seed-0 attempts (2026-12-07) timed out downloading the dataset on the runner, so datasets are now fetched once by `dataset.yml` into the Actions cache. CIFAR-100 and the P4 ablations were not run. |
| P-c | Shards: each Actions job trains ≤ 21 min (wall clock from process start) and then writes a full checkpoint (model, all optimisers, torch RNG, data-order generator + current permutation, epoch / block / batch counters, running loss accumulators, metrics). Resume is bit-exact on the same machine (`tests/test_resume.py`). Successive shards may land on different runner CPU models (logged in `runinfo.json`); floating-point kernels can then differ in the last bits, so a sharded run is a valid run of the protocol but not bit-identical to an unsharded one. |
| P-d | Threads: PyTorch's default on the 4-vCPU runner. `runinfo.json` records `torch_threads` = 2 for every shard (PyTorch counts physical cores). CPU float32; no AMP, no `torch.compile`. Runner CPU models vary between shards (AMD EPYC 7763/9V45/9V74, Intel Xeon Platinum 8370C/8573C, Intel Xeon 6973P-C/6975P-C). Throughput (per-epoch averages) ranged from 10.6 to 24.9 block-steps/s. |
| P-e | Throughput metric `steps_per_sec` in `metrics.csv` counts **block-steps** for NoProp (one block forward+backward on a batch) and **full-network steps** for backprop (T block forwards + backwards). `status.json` also gives `shard_block_steps_per_sec` normalised to block-steps for both. |

## Not implemented / not run

NoProp-CT, NoProp-FM, the adjoint baseline, the posterior head (Fig. 6) and Tiny ImageNet (Table 2) are **not implemented / not run (budget)**. GPU memory (Table 3) cannot be measured on CPU runners.
