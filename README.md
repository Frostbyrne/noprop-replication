# Replication: NoProp (discrete-time) on MNIST — work in progress

This is an independent re-implementation and multi-seed replication of Li, Teh and Pascanu, *NoProp: Training Neural Networks without (Full) Back-propagation or (Full) Forward-propagation* (CoLLAs 2025; [arXiv:2503.24322](https://arxiv.org/abs/2503.24322) v1/v2). No official code exists. Everything here is written from the paper, following [`SPEC.md`](SPEC.md). Every ambiguity and departure is listed in [`DEVIATIONS.md`](DEVIATIONS.md).

All training runs on CPU-only GitHub Actions runners. The work is split into resumable shards of ≤ 21 minutes each, with checkpoint and resume bit-exact on the same machine. At most 2 jobs run at a time.

**Status (2026-12-07): reduced budget.**
- MNIST: 3 seeds × {NoProp-DT, backprop} with one-hot labels, trained to **20 of the paper's 100 epochs**. The LR is constant, so a 20-epoch run is an exact prefix of the 100-epoch run and can be extended from its checkpoint.
- CIFAR-10: not run. The two seed-0 shards started after MNIST finished both hit the 25-minute step timeout while torchvision was still downloading CIFAR-10 from its source on the runner (≈91% after 25 min). No CIFAR training happened. Next step: a separate, cached dataset-fetch job or a faster mirror.
- Not run (budget): CIFAR-100, the embedding/T/schedule ablations, NoProp-CT/FM, the adjoint baseline and Tiny ImageNet.

## Results so far (MNIST, one-hot, epoch 20 of 100)

The test number is the mean of 5 stochastic inference runs per seed. We report the seed-level mean ± SD (n = 3). The full table is in [`results/SUMMARY.md`](results/SUMMARY.md); per-epoch metrics are in `results/mnist/<method>/seed<k>/metrics.csv`.

| method | test, epoch 5 | test, epoch 10 | test, epoch 15 | **test, epoch 20** | train, epoch 20 | paper test (100 ep) | paper train |
|---|---|---|---|---|---|---|---|
| NoProp-DT | 98.85 ± 0.05 | 99.08 ± 0.02 | 99.22 ± 0.03 | **99.27 ± 0.05** | 99.56 | 99.47 ± 0.05 | 99.92 |
| Backprop (same blocks, end to end) | 98.83 ± 0.19 | 99.18 ± 0.06 | 99.33 ± 0.07 | **99.33 ± 0.07** | 99.78 | 99.46 ± 0.06 | 100.0 |

The NoProp − backprop difference, paired by seed index at epoch 20, is −0.06 points (per-seed −0.19, −0.00, +0.01; 95% t-interval [−0.33, +0.21]).

## Verdicts

| Claim | Verdict | Evidence |
|---|---|---|
| NoProp-DT trains this architecture to backprop-level MNIST accuracy (Table 1: 99.47 vs 99.46). | **Consistent at reduced budget (20 of 100 epochs)**; not yet reproduced | At epoch 20, NoProp-DT reaches 99.27 ± 0.05 and backprop 99.33 ± 0.07, a gap of about 0.06 points. Both are still about 0.15–0.2 below the paper's 100-epoch numbers and both are still rising. With 3 seeds, a difference of ≤ 0.1 point cannot be resolved. |
| NoProp-DT fits the training set less than backprop (paper: 99.92 vs 100.0 on MNIST; much larger gap on CIFAR). | **Same direction on MNIST at reduced budget** | Train accuracy at epoch 20 is 99.56 for NoProp-DT vs 99.78 for backprop. |
| CIFAR-10 / CIFAR-100 parity (79.25 vs 79.92; 45.93 vs 45.85). | **Not run (budget + dataset-download timeout)** | No CIFAR epoch was trained (see Status). This is not evidence for or against the claim. |
| Embedding variants (dim=20, prototype), NoProp-CT/FM, adjoint, Tiny ImageNet, memory (Table 3). | **Not run (budget / CPU-only)** | – |

## Finding: the literal backprop baseline fails with PyTorch's default initialisation

The paper's baseline (Eq. 17–19) feeds each block's **softmax** output, mixed by z_t = (1−α_t) z_{t−1} + α_t û_t, into a linear output layer p̂_out and trains end to end with cross-entropy. The paper does not state an initialisation.

With PyTorch's default `nn.Linear` init for p̂_out, all three of our MNIST seeds stalled at **70.7 / 79.2 / 69.6 %** test accuracy after 3–6 epochs (`results/mnist/backprop-defaultinit/`):
- 2–3 digit classes sat at ≈0% accuracy and the other classes at ≈99%.
- **Mechanism.** The block softmaxes saturate on simplex vertices. A random p̂_out maps only 3–5 of the 10 vertices to distinct classes at init (10 seeds checked). A class whose images land on an already-claimed vertex receives almost no gradient through the saturated softmax.

Initialising p̂_out to W_Embed (the identity for one-hot labels, bias 0) removes the problem:
- 93.9–98.3% test accuracy after the first epoch, with no class below 73%; 99.27–99.40% at epoch 20.
- On synthetic data, 99–100% within 50 steps, versus 55% after 200 steps with the default init.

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
```

To extend the committed runs to the paper's 100 epochs, run `python scripts/driver.py --max-priority 1 --epochs 100`. Checkpoint artifacts are kept for 10 days.

## Credit

Method and experiments: Qinyu Li, Yee Whye Teh, Razvan Pascanu. This repository is an independent re-implementation; please cite the original paper.
