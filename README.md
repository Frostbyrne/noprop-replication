# Replication: NoProp (Li, Teh, Pascanu, 2025)

Independent re-implementation and multi-seed replication of *NoProp: Training Neural Networks without (Full) Back-propagation or (Full) Forward-propagation* by Qinyu Li, Yee Whye Teh and Razvan Pascanu (CoLLAs 2025; [arXiv:2503.24322](https://arxiv.org/abs/2503.24322) v1/v2). No official code exists; everything here is written from the paper, following [`SPEC.md`](SPEC.md), with every ambiguity and departure listed in [`DEVIATIONS.md`](DEVIATIONS.md).

**Report:** https://frostbyrne.github.io/noprop-replication/

**Status (2026-12-07): interim, reduced budget.** Only MNIST has been trained (3 seeds × {NoProp-DT, backprop}, one-hot, **20 of the paper's 100 epochs**). No CIFAR epoch was trained. "Not tested" means not run; it is not evidence against a claim.

## Verdicts

Test accuracy = mean of 5 stochastic inference runs per seed; ± = SD across 3 seeds.

| Claim (paper) | Verdict | Evidence |
|---|---|---|
| Table 5: one discrete-time block has 0.92M / 1.22M / 1.25M parameters (MNIST / CIFAR-10 / CIFAR-100). | **Reproduced** | Our Fig. 5 block: 919,946 / 1,215,434 / 1,250,084 (1,229,604 with dim=20). Requires unpadded convs; Table 5 counts one block. Unit-tested. |
| Table 1, MNIST: NoProp-DT matches backprop (99.47 ± 0.05 vs 99.46 ± 0.06, 100 epochs). | **Consistent at reduced budget** (20/100 epochs; not a reproduction) | Epoch 20: 99.27 ± 0.05 vs 99.33 ± 0.07; paired diff −0.06, 95% CI [−0.33, +0.21], n = 3. Our values are 0.20 (NoProp-DT) and 0.13 (backprop) below the paper's 100-epoch values. NoProp-DT test accuracy was still rising (99.22 → 99.27 from epoch 15 to 20); backprop was flat (99.34 → 99.33). |
| Table 1 pattern (our reading; the paper does not discuss it): NoProp-DT has lower train accuracy than backprop (MNIST 99.92 vs 100; CIFAR-10 95.0 vs 99.98; CIFAR-100 85.0 vs 98.6). | **Consistent at reduced budget** (MNIST direction only) | MNIST epoch 20: 99.56 ± 0.05 vs 99.78 ± 0.02. CIFAR, where the gap is large, not tested. |
| Eq. 17–19 backprop baseline reaches 99.46% on MNIST. | **Partially** (needs an unstated init; 20/100 epochs) | Default PyTorch init of p̂_out: 3/3 seeds stuck at 70.7 / 79.2 / 69.6% after 6 / 4 / 3 epochs. With p̂_out = W_embed: 99.27–99.40% at epoch 20, not yet at 99.46. See below. |
| Table 1, CIFAR-10 (79.25 vs 79.92) | **Not tested** | Dataset-download timeout on the runner; zero epochs trained. |
| Table 1, CIFAR-100 (45.93 vs 45.85) | **Not tested** | Not run (budget). |
| dim=20 / prototype embeddings; Fig. 7 ablation | **Not tested** | Not run (budget). |
| Table 3: lower GPU memory | **Not tested** | CPU-only runners. |
| NoProp-CT / FM, adjoint (Table 1, Fig. 4); Tiny ImageNet (Table 2) | **Not tested** | Not implemented (budget). |

![MNIST accuracy curves](docs/fig/mnist_accuracy.png)

## Results (MNIST, one-hot, epoch 20 of 100)

The test number is the mean of 5 stochastic inference runs per seed. We report the seed-level mean ± SD (n = 3). The full table is in [`results/SUMMARY.md`](results/SUMMARY.md); per-epoch metrics are in `results/mnist/<method>/seed<k>/metrics.csv`.

| method | test, epoch 5 | test, epoch 10 | test, epoch 15 | **test, epoch 20** | train, epoch 20 | paper test (100 ep) | paper train |
|---|---|---|---|---|---|---|---|
| NoProp-DT | 98.85 ± 0.05 | 99.08 ± 0.02 | 99.22 ± 0.03 | **99.27 ± 0.05** | 99.56 | 99.47 ± 0.05 | 99.92 |
| Backprop (same blocks, end to end) | 98.83 ± 0.19 | 99.18 ± 0.06 | 99.33 ± 0.07 | **99.33 ± 0.07** | 99.78 | 99.46 ± 0.06 | 100.0 |

The NoProp − backprop difference, paired by seed index at epoch 20, is −0.06 points (per-seed −0.19, −0.00, +0.01; 95% t-interval [−0.33, +0.21]).

## Finding: the literal backprop baseline fails with PyTorch's default initialisation

The paper's baseline (Eq. 17–19) feeds each block's **softmax** output, mixed by z_t = (1−α_t) z_{t−1} + α_t û_t, into a linear output layer p̂_out and trains end to end with cross-entropy. The paper does not state an initialisation.

With PyTorch's default `nn.Linear` init for p̂_out, all three of our MNIST seeds were stuck at **70.7 / 79.2 / 69.6 %** test accuracy when stopped after 6 / 4 / 3 epochs (`results/mnist/backprop-defaultinit/`). For comparison, the W_embed-init runs were at 93.9–98.3% after one epoch.
- Seed 0, the only one with per-class logging (added after seeds 1–2 were stopped): 3 digit classes (5, 8, 9) at ≤ 2.3% test accuracy at epochs 4–6, the other 7 at ≥ 97.6%. Seeds 1 and 2 have no per-class log; their accuracies (79.2, 69.6) are consistent with 2 and 3 dead classes, but this is inferred, not measured.
- **Mechanism.** The block softmaxes saturate on simplex vertices. A random p̂_out maps only 3–5 of the 10 vertices to distinct classes at init (10 seeds checked; `scripts/check_init_vertices.py`). A class whose images land on an already-claimed vertex receives almost no gradient through the saturated softmax.

Initialising p̂_out to W_Embed (the identity for one-hot labels, bias 0) removes the problem:
- 93.9–98.3% test accuracy after the first epoch, with no class below 73%; 99.27–99.40% at epoch 20.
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
| [`.github/workflows/train.yml`](.github/workflows/train.yml), [`scripts/driver.py`](scripts/driver.py), [`.github/plans/runs.json`](.github/plans/runs.json) | Shard workflow. Datasets are downloaded on the runner. Checkpoint and metrics go to artifacts. The driver keeps ≤ 2 active runs of this repo (counting queued and pending) and chains shards. |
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

To extend the committed runs to the paper's 100 epochs, run `python scripts/driver.py --max-priority 1 --epochs 100`. Checkpoint artifacts are kept for 10 days.

## Credit

Method and experiments: Qinyu Li, Yee Whye Teh, Razvan Pascanu. This repository is an independent re-implementation; please cite the original paper.

To cite this replication, see [`CITATION.cff`](CITATION.cff). Licence: MIT ([`LICENSE`](LICENSE)).

## Not run and why

- CIFAR-10: both seed-0 first shards hit the 25-minute step timeout while torchvision was still downloading the dataset on the runner (≈91% after 25 min). Next step: a separate cached dataset-fetch job or a faster mirror.
- Not run (budget): CIFAR-100, the embedding / T / schedule-clip / α-init ablations, NoProp-CT/FM, the adjoint baseline and Tiny ImageNet. GPU memory (Table 3) cannot be measured on CPU runners.
- The planned P1 Stage A was 25 epochs; the runs stopped at 20. No release is tagged until the planned P1 runs are complete.
