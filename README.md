# Replication: NoProp (Li, Teh, Pascanu, 2025)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25011734.svg)](https://doi.org/10.5281/zenodo.25011734)

Independent re-implementation and multi-seed replication of *NoProp: Training Neural Networks without (Full) Back-propagation or (Full) Forward-propagation* by Qinyu Li, Yee Whye Teh and Razvan Pascanu (CoLLAs 2025; [arXiv:2503.24322](https://arxiv.org/abs/2503.24322) v1/v2). No official code exists; everything here is written from the paper, following [`SPEC.md`](SPEC.md), with every ambiguity and departure listed in [`DEVIATIONS.md`](DEVIATIONS.md).

**Report:** https://frostbyrne.github.io/noprop-replication/

**Status (2026-12-08): interim, reduced budget.** Only MNIST has results so far (3 seeds × {NoProp-DT, backprop}, one-hot, **40 of the paper's 100 epochs**; the extension to 100 is running). CIFAR-10 (3 seeds × 2 methods, 40 then 150 epochs) is queued behind it; the dataset now comes from the Actions cache, so the earlier download timeout no longer blocks it. "Not tested" means not run; it is not evidence against a claim.

## Verdicts

Test accuracy = mean of 5 stochastic inference runs per seed; ± = SD across 3 seeds.

| Claim (paper) | Verdict | Evidence |
|---|---|---|
| Table 5: one discrete-time block has 0.92M / 1.22M / 1.25M parameters (MNIST / CIFAR-10 / CIFAR-100). | **Reproduced** | Our Fig. 5 block: 919,946 / 1,215,434 / 1,250,084 (1,229,604 with dim=20). Requires unpadded convs; Table 5 counts one block. Unit-tested. |
| Table 1, MNIST: NoProp-DT matches backprop (99.47 ± 0.05 vs 99.46 ± 0.06, 100 epochs). | **Consistent at reduced budget** (40/100 epochs; not a reproduction) | Epoch 40: 99.40 ± 0.04 vs 99.43 ± 0.07; paired diff −0.02, 95% CI [−0.25, +0.20], n = 3. Our values are 0.07 (NoProp-DT) and 0.03 (backprop) below the paper's 100-epoch values. NoProp-DT test accuracy was still rising (99.27 / 99.35 / 99.40 at epochs 20 / 30 / 40); backprop was flat after epoch 30 (99.45 / 99.46 / 99.43 at epochs 30 / 35 / 40). |
| Table 1 pattern (our reading; the paper does not discuss it): NoProp-DT has lower train accuracy than backprop (MNIST 99.92 vs 100; CIFAR-10 95.0 vs 99.98; CIFAR-100 85.0 vs 98.6). | **Consistent at reduced budget** (MNIST direction only) | MNIST epoch 40: 99.81 ± 0.01 vs 99.93 ± 0.01. CIFAR, where the gap is large, not tested yet. |
| Eq. 17–19 backprop baseline reaches 99.46% on MNIST. | **Partially** (needs an unstated init; 40/100 epochs) | Default PyTorch init of p̂_out: 3/3 seeds stuck at 70.7 / 79.2 / 69.6% after 6 / 4 / 3 epochs. With p̂_out = W_embed: 99.36–99.49% at epoch 40 (mean 99.43 vs the paper's 99.46). See below. |
| Table 1, CIFAR-10 (79.25 vs 79.92) | **Not tested** (queued) | No completed epoch yet. The first attempts timed out downloading the dataset; fixed by caching it (`dataset.yml`). |
| Table 1, CIFAR-100 (45.93 vs 45.85) | **Not tested** | Not run (budget). |
| dim=20 / prototype embeddings; Fig. 7 ablation | **Not tested** | Not run (budget). |
| Table 3: lower GPU memory | **Not tested** | CPU-only runners. |
| NoProp-CT / FM, adjoint (Table 1, Fig. 4); Tiny ImageNet (Table 2) | **Not tested** | Not implemented (budget). |

![MNIST accuracy curves](docs/fig/mnist_accuracy.png)

## Results (MNIST, one-hot, epoch 40 of 100)

The test number is the mean of 5 stochastic inference runs per seed. We report the seed-level mean ± SD (n = 3). The full table is in [`results/SUMMARY.md`](results/SUMMARY.md); per-epoch metrics are in `results/mnist/<method>/seed<k>/metrics.csv`.

| method | test, epoch 10 | test, epoch 20 | test, epoch 30 | **test, epoch 40** | train, epoch 40 | paper test (100 ep) | paper train |
|---|---|---|---|---|---|---|---|
| NoProp-DT | 99.08 ± 0.02 | 99.27 ± 0.05 | 99.35 ± 0.04 | **99.40 ± 0.04** | 99.81 | 99.47 ± 0.05 | 99.92 |
| Backprop (same blocks, end to end) | 99.18 ± 0.06 | 99.33 ± 0.07 | 99.45 ± 0.04 | **99.43 ± 0.07** | 99.93 | 99.46 ± 0.06 | 100.0 |

The NoProp − backprop difference, paired by seed index at epoch 40, is −0.02 points (per-seed −0.07, +0.08, −0.08; 95% t-interval [−0.25, +0.20]). At epoch 20 it was −0.06 [−0.33, +0.21].

## Finding: the literal backprop baseline fails with PyTorch's default initialisation

The paper's baseline (Eq. 17–19) feeds each block's **softmax** output, mixed by z_t = (1−α_t) z_{t−1} + α_t û_t, into a linear output layer p̂_out and trains end to end with cross-entropy. The paper does not state an initialisation.

With PyTorch's default `nn.Linear` init for p̂_out, all three of our MNIST seeds were stuck at **70.7 / 79.2 / 69.6 %** test accuracy when stopped after 6 / 4 / 3 epochs (`results/mnist/backprop-defaultinit/`). For comparison, the W_embed-init runs were at 93.9–98.3% after one epoch.
- Seed 0, the only one with per-class logging (added after seeds 1–2 were stopped): 3 digit classes (5, 8, 9) at ≤ 2.3% test accuracy at epochs 4–6, the other 7 at ≥ 97.6%. Seeds 1 and 2 have no per-class log; their accuracies (79.2, 69.6) are consistent with 2 and 3 dead classes, but this is inferred, not measured.
- **Mechanism.** The block softmaxes saturate on simplex vertices. A random p̂_out maps only 3–5 of the 10 vertices to distinct classes at init (10 seeds checked; `scripts/check_init_vertices.py`). A class whose images land on an already-claimed vertex receives almost no gradient through the saturated softmax.

Initialising p̂_out to W_Embed (the identity for one-hot labels, bias 0) removes the problem:
- 93.9–98.3% test accuracy after the first epoch, with no class below 73%; 99.36–99.49% at epoch 40.
- On the built-in synthetic dataset (review rerun, seed 0, T = 10, batch 128; `python -m noprop.train --dataset synthetic --method backprop --out_init {embed|default} --epochs 13|50`): identity init 99.2% test after 40 steps and 100% after 44; default init 9.8% for the first 16 steps and 64.5% after 200 steps. (An earlier, uncommitted check had reported 55% at 200 steps for the default init.)

All backprop numbers above use this init (`--out_init embed`). The default-init runs are kept as evidence and excluded from comparisons ([`DEVIATIONS.md`](DEVIATIONS.md) D6). NoProp-DT keeps the default init: its output layer is trained directly on z_T ≈ u_y and does not suffer from this.

*Speculation, untested:* the paper's large backprop spreads on CIFAR-100 (train 98.63 ± 1.34 one-hot, 94.28 ± 7.43 dim=20) and on Tiny ImageNet (train 75.66 ± 33.67) look like occasional baseline failures of this kind.

## Implementation

| path | what |
|---|---|
| [`src/noprop/model.py`](src/noprop/model.py) | Fig. 5 block. Its parameter counts match Table 5 exactly (0.920M / 1.215M / 1.250M per block), which requires unpadded convolutions. Also: the Algorithm-1 per-block loss, Eq. 3 inference and the Eq. 17–19 backprop baseline. |
| [`src/noprop/schedule.py`](src/noprop/schedule.py) | Cosine schedule on the paper's index convention (z_0 noise, z_T clean), with ᾱ clipped to ≤ 0.999 (SPEC A1). |
| [`src/noprop/train.py`](src/noprop/train.py) | Resumable training. One epoch = T passes, one per block, each with its own AdamW. Wall-clock checkpointing covers model, optimisers, RNG, data order and counters. |
| [`tests/`](tests) | Tests for: Table 5 parameter counts; the per-block loss against a manual recomputation; **gradient isolation** (block t's loss produces gradients only in block t + p̂_out (+ W_Embed), and other blocks stay bitwise unchanged after a step); inference shapes and determinism; bit-exact resume; config guard. |
| [`.github/workflows/train.yml`](.github/workflows/train.yml), [`scripts/driver.py`](scripts/driver.py), [`.github/plans/runs.json`](.github/plans/runs.json) | Shard workflow. Datasets are fetched once by [`dataset.yml`](.github/workflows/dataset.yml) (canonical torchvision source, md5-checked) into the Actions cache; shards restore them and never download. Checkpoint and metrics go to artifacts. The driver keeps ≤ 2 active runs of this repo (counting queued and pending) and chains shards. |
| [`scripts/summarize.py`](scripts/summarize.py) → [`results/SUMMARY.md`](results/SUMMARY.md) | Per-run table, matched-epoch comparison, paired differences, and the list of runs not run. |

## Rerun

```bash
pip install -r requirements-ci.txt pytest
PYTHONPATH=src python -m pytest tests                      # ~1 min on 2 cores, synthetic data only
PYTHONPATH=src python -m noprop.train --dataset mnist --method noprop --seed 0 --epochs 100 --out out/np0
PYTHONPATH=src python -m noprop.train --dataset mnist --method backprop --out_init embed --seed 0 --epochs 100 --out out/bp0
python scripts/summarize.py
pip install matplotlib numpy && python analysis/make_figures.py   # docs/fig/*.png, analysis/key_numbers.json
```

To extend runs, e.g. `python scripts/driver.py --max-priority 2 --targets cifar10-=40` (MNIST to its paper 100 epochs, CIFAR-10 to 40). Checkpoint artifacts are kept for 10 days.

## Credit

Method and experiments: Qinyu Li, Yee Whye Teh, Razvan Pascanu. This repository is an independent re-implementation; please cite the original paper.

To cite this replication, see [`CITATION.cff`](CITATION.cff). Licence: MIT ([`LICENSE`](LICENSE)).

## Not run and why

- CIFAR-10: queued behind the MNIST extension. The first seed-0 attempts (2026-12-07) hit the 25-minute step timeout while torchvision was still downloading the dataset; since 2026-12-08 the dataset is fetched once (16 parallel range requests, ~1 min) into the Actions cache and restored by every shard.
- Not run (budget): CIFAR-100, the embedding / T / schedule-clip / α-init ablations, NoProp-CT/FM, the adjoint baseline and Tiny ImageNet. GPU memory (Table 3) cannot be measured on CPU runners.
- No release is tagged until the MNIST runs reach the paper's 100 epochs.
