# SPEC: replicating NoProp (arXiv 2503.24322)

Li, Teh, Pascanu. *NoProp: Training Neural Networks without (Full) Back-propagation or (Full) Forward-propagation*.
arXiv [2503.24322](https://arxiv.org/abs/2503.24322): v1, 31 Mar 2025; v2, 17 Aug 2025 ("Camera-ready version for CoLLAs 2025").
Published in PMLR 330 (CoLLAs 2025), pp. 525–544: <https://proceedings.mlr.press/v330/li26a.html>. The PMLR page links no code and no OpenReview page.

Sources were fetched 2026-12-07: the abs pages, PDFs and HTML for v1 and v2. PDF sha256 prefixes: v1 `3561c3691ae09d3c`, v2 `993ff39c417d8958`.
Sections, tables and equations below are numbered as in **v2** unless stated otherwise. Text in "quotes" is verbatim from the paper.

Status of this document: this is the pre-experiment plan, written before any run (commit d408052) and kept unchanged as a record of what was planned. When it was written **no experiment had been run**, and no number below is ours unless it is explicitly marked as a local timing measurement. Results are in `README.md`, `results/SUMMARY.md` and the report; departures from this plan are in `DEVIATIONS.md`.

---

## 1. Quantitative claims

### 1.1 Table 1: test and train accuracy (%). Identical in v1 and v2.

Caption: "Means and standard errors are computed from 15 values per method, obtained from 3 seeds and 5 inference runs per seed." Embedding variants:
- *one-hot*: fixed one-hot label embedding.
- *dim=20*: learned label embedding of dimension 20.
- *prototype*: learned embedding of dimension equal to the image size (784 or 3072).

| Method | MNIST train | MNIST test | C10 train | C10 test | C100 train | C100 test |
|---|---|---|---|---|---|---|
| Backprop (one-hot) | 100.0±0.0 | 99.46±0.06 | 99.98±0.01 | 79.92±0.14 | 98.63±1.34 | 45.85±2.07 |
| Backprop (dim=20) | 99.99±0.0 | 99.43±0.03 | 99.96±0.02 | 79.3±0.52 | 94.28±7.43 | 46.57±0.87 |
| Backprop (prototype) | 99.99±0.01 | 99.44±0.05 | 99.97±0.01 | 79.58±0.44 | 99.19±0.71 | 47.8±0.19 |
| **NoProp-DT (one-hot)** | 99.92±0.01 | **99.47±0.05** | 95.02±0.19 | **79.25±0.28** | 84.97±0.67 | **45.93±0.46** |
| **NoProp-DT (dim=20)** | 99.93±0.01 | **99.49±0.04** | 94.95±0.09 | **79.12±0.37** | 83.25±0.39 | **45.19±0.22** |
| **NoProp-DT (prototype)** | 99.97±0.0 | **99.54±0.04** | 97.23±0.11 | **80.54±0.2** | 90.7±0.14 | **46.06±0.25** |
| Adjoint (one-hot) | 98.7±0.13 | 98.62±0.14 | 70.64±0.49 | 66.78±0.76 | 26.72±0.81 | 25.03±0.7 |
| NoProp-CT (one-hot) | 97.88±0.61 | 97.84±0.71 | 97.31±0.84 | 73.35±0.55 | 75.1±3.43 | 33.66±0.5 |
| NoProp-CT (dim=20) | 97.7±0.42 | 97.7±0.51 | 94.88±3.08 | 71.77±2.47 | 74.22±2.33 | 33.99±1.08 |
| NoProp-CT (prototype) | 97.18±1.02 | 97.17±0.94 | 86.2±7.34 | 66.54±3.63 | 40.88±10.72 | 21.31±4.17 |
| NoProp-FM (one-hot) | 99.97±0.0 | 99.21±0.09 | 98.46±0.4 | 73.14±0.9 | 12.69±10.4 | 6.38±4.9 |
| NoProp-FM (dim=20) | 99.99±0.0 | 99.29±0.05 | 99.49±0.15 | 73.5±0.28 | 83.49±4.62 | 31.14±0.52 |
| NoProp-FM (prototype) | 99.27±0.09 | 98.52±0.16 | 99.8±0.03 | 75.18±0.57 | 96.37±1.09 | 37.57±0.32 |
| Forward-Forward (cited) | – | 98.63 | – | – | – | – |
| Forward Gradient LG-FG-A (cited, Ren et al. 2022) | 100.00 | 97.45 | 80.61 | 69.32 | – | – |
| Difference Target Prop (cited) | – | 98.06 | – | 50.71 | – | – |

Headline claim (v2 §4): "NoProp-DT achieves performance comparable to or better than back-propagation on MNIST, CIFAR-10, and CIFAR-100 in the discrete-time setting."
Conclusion (v2): "achieving performance comparable to full back-propagation on the same architecture".

Our reading of the table (these observations are not paper claims):
- The NoProp-DT and backprop test gaps are mostly within about 1 point.
- NoProp-DT has much lower *train* accuracy on CIFAR. On CIFAR-10 it is 95.0 vs 99.98; on CIFAR-100 it is 85.0 vs 98.6. NoProp-DT fits the training set less and generalises about as well.
- Backprop CIFAR-100 has large spreads: one-hot test ±2.07, dim=20 train ±7.43. This suggests unstable baseline runs.
- **Statistical caveat.** The 15 values are 3 seeds × 5 stochastic inference passes. These values are not independent, so the reported SE understates seed-to-seed uncertainty. With n = 3 seeds, none of the MNIST differences (≤ 0.1 pt) can be resolved.

### 1.2 Table 2: Tiny ImageNet, NoProp-DT vs backprop. New in v2.

| Method | Train | Test |
|---|---|---|
| Backprop (one-hot) | 75.66±33.67 | 23.83±6.7 |
| Backprop (prototype) | 99.82±0.02 | 31.26±0.1 |
| NoProp-DT (one-hot) | 69.78±1.71 | 26.55±0.4 |
| NoProp-DT (prototype) | 78.45±0.97 | 25.65±0.19 |

The paper calls this "a limited evaluation ... should be viewed as a proof of concept". The one-hot backprop train value of 75.66 ± 33.67 indicates that at least one seed failed. This table is **out of scope** for this replication (CPU budget).

### 1.3 Table 3 (v1: Table 2): process GPU memory (GB), one-hot. Identical in v1 and v2.

| Method | MNIST | CIFAR-10 | CIFAR-100 |
|---|---|---|---|
| Backprop | 0.87 | 1.17 | 1.73 |
| NoProp-DT | 0.49 | 0.64 | 1.23 |
| Adjoint | 2.32 | 6.23 | 6.45 |
| NoProp-CT | 1.05 | 0.45 | 0.50 |
| NoProp-FM | 1.06 | 0.44 | 0.49 |

"Process GPU memory allocated" includes the CUDA context, and the measurement method is not given. We have no GPU, so this cannot be replicated directly. A CPU proxy is possible: peak activation and parameter memory from `torch.profiler` or analytic counts. It would be reported as a proxy only.

### 1.4 Figures with quantitative content

| Figure (v2 / v1) | Content |
|---|---|
| Fig. 4 / Fig. 3 | Test accuracy vs cumulative wall-clock training time, continuous-time. NoProp-CT/FM is faster and more accurate than adjoint on CIFAR. NoProp-FM one-hot fails on CIFAR-100. GPU timing: out of scope. |
| Fig. 6 / Fig. 4 | Ablation: softmax (Eq. 14) vs "posterior" (Eq. 15–16) class-probability head for NoProp-DT. Text: "no consistent advantage". Visually, CIFAR-10 prototype + posterior reaches about 81.4 vs 80.5 for softmax. |
| Fig. 7 / Fig. 5 | Ablation: W_Embed initialisation (orthogonal / prototype / random) for the prototype-dimension embedding. Bars: MNIST ≈ 99.51 / 99.54 / 99.54; C10 ≈ 80.9 / 80.55 / 80.8; C100 ≈ 46.15 / 46.05 / 45.7. **The bars are identical in v1 and v2, but the text conclusion was reversed** (see 1.6). |
| Fig. 3 / Fig. 2 | Learned CIFAR-10 image prototypes (qualitative). |

### 1.5 Table 4 (v1: Table 3): hyperparameters. Identical in v1 and v2.

| Dataset | Method | Batch | Epochs | Optimiser | LR | WD | T | η |
|---|---|---|---|---|---|---|---|---|
| MNIST | Backprop | 128 | 100 | AdamW | 1e-3 | 1e-3 | 10 | – |
| MNIST | NoProp-DT | 128 | 100 | AdamW | 1e-3 | 1e-3 | 10 | 0.1 |
| MNIST | Adjoint | 128 | 2 | AdamW | 1e-3 | 1e-3 | 1000 | – |
| MNIST | NoProp-CT / FM | 128 | 100 | Adam | 1e-3 | 1e-3 | 1000 | 1 / – |
| CIFAR-10 | Backprop | 128 | 150 | AdamW | 1e-3 | 1e-3 | 10 | – |
| CIFAR-10 | NoProp-DT | 128 | 150 | AdamW | 1e-3 | 1e-3 | 10 | 0.1 |
| CIFAR-10 | Adjoint | 128 | 4 | AdamW | 1e-3 | 1e-3 | 1000 | – |
| CIFAR-10 | NoProp-CT / FM | 128 | 500 | Adam | 1e-3 | 1e-3 | 1000 | 1 / – |
| CIFAR-100 | Backprop | 128 | 150 | AdamW | 1e-3 | 1e-3 | 10 | – |
| CIFAR-100 | NoProp-DT | 128 | 150 | AdamW | 1e-3 | 1e-3 | 10 | 0.1 |
| CIFAR-100 | Adjoint | 128 | 4 | AdamW | 1e-3 | 1e-3 | 1000 | – |
| CIFAR-100 | NoProp-CT / FM | 128 | 1000 | Adam | 1e-3 | 1e-3 | 1000 | 1 / – |

No LR schedule is mentioned, so we assume a constant LR. This matters for the plan (§4): a run truncated at epoch E is then an exact prefix of the full protocol.

Table 5 (new in v2) gives parameter counts. Discrete-time:

| Dataset | one-hot | dim=20 | prototype |
|---|---|---|---|
| MNIST | 0.92M | 0.92M | 1.40M |
| CIFAR-10 | 1.22M | 1.22M | 1.99M |
| CIFAR-100 | 1.25M | 1.23M | 2.00M |
| Tiny ImageNet | 2.45M | – | 4.30M (prototype dim 12288) |

Continuous-time: MNIST 0.87 / 0.87 / 1.48M; C10 1.16 / 1.17 / 2.07M; C100 1.20 / 1.18 / 2.08M.

**Our check.** We built Figure 5 (left) in PyTorch with *unpadded* 3×3 convs. One block gives 0.920M (MNIST), 1.215M (C10), 1.250M (C100) and 1.230M (C100, dim=20), which matches Table 5. With padding=1 the counts would be 2.00 / 2.49 / 2.53M. **Conclusions:**
- Table 5 counts **one block**, so the T=10 network has about 10× these parameters.
- The convolutions use **no padding**.

### 1.6 What changed between v1 and v2

| Item | v1 (Mar 2025) | v2 (Aug 2025, CoLLAs camera-ready) |
|---|---|---|
| Title | "...without Back-propagation or Forward-propagation" | "...without **Full** Back-propagation or **Full** Forward-propagation". The PMLR proceedings page still shows the v1 title. |
| Abstract | "does not rely on either forward or backwards propagation"; "a new family of **gradient-free** learning methods"; NoProp "achieves superior accuracy, is easier to use and computationally more efficient compared to other existing back-propagation-free methods" | "does not rely on either forward or backwards propagation **across the entire network** ... using only local targets and **back-propagation within the block**". The "gradient-free" and "superior accuracy" claims are removed. It now reads "is a viable learning algorithm, is easy to use and computationally efficient". |
| Terminology | "layer" | "block" throughout. A block is defined as "either a single layer or a group of consecutive layers". |
| Datasets paragraph | "We use the standard training/test set splits. In our experiments, we do not apply any data augmentation techniques to these datasets." | **Removed.** No statement on augmentation or splits remains. |
| Related work | §3.1 "Back-propagation-free methods" | Rewritten as "Alternative methods to back-propagation". New Figure 2 compares weight-update schemes. A new §3.2 covers diffusion/flow-matching related work (CARD, etc.). |
| Table 1 | — | All numbers are identical. Only the section label changed: "Previous back-propagation-free methods" became "Previous methods without full back-propagation". |
| Main-results text | "NoProp-DT outperforms prior back-propagation-free methods ... our method offers the distinct advantage of not requiring a forward pass" | "direct comparisons are challenging ... improvements cannot be solely credited to our approach" |
| New results | — | Table 2 (Tiny ImageNet) and Table 5 (parameter counts). The Fig. 5 caption gains an extra Tiny-ImageNet conv layer. |
| Memory table | Table 2 | Table 3; numbers identical |
| Hyperparameter table | Table 3 | Table 4; identical |
| Embedding-init ablation text | "both orthogonal and prototype initializations are generally comparable to or outperform random initializations" | "random initializations are comparable to orthogonal and prototype initializations". Same figure, opposite wording. The v2 wording matches the bars better: random ≥ prototype on MNIST and CIFAR-10. |
| Conclusion | "NoProp is significantly more performant than previous back-propagation-free methods while ... simpler, more robust, and more computationally efficient" | "comparable to full back-propagation on the same architecture". Limitations (small-scale datasets, cost of broadcasting inputs) and a continual-learning outlook are added. |
| Method / equations / Algorithms 1–3 | — | Unchanged (Eq. 1–16, Alg. 1–3, App. A–B), apart from layer→block wording. |

---

## 2. NoProp-DT method: exact specification and ambiguities

### 2.1 Probabilistic model (v2 §2.1)

Latents are z_0, …, z_T ∈ R^d. **Index convention: z_0 is pure noise and z_T is the clean end.** This is the reverse of DDPM.

- Variational posterior (Eq. 5): q(z_T|y) = N(√α_T u_y, 1−α_T) and q(z_{t−1}|z_t) = N(√α_{t−1} z_t, 1−α_{t−1}).
- Marginals (Eq. 6): q(z_t|y) = N(√ᾱ_t u_y, 1−ᾱ_t), with **ᾱ_t = ∏_{s=t}^{T} α_s**.
- SNR(t) = ᾱ_t/(1−ᾱ_t), increasing in t.
- Posterior step (Eq. 6, App. A.3): q(z_t|z_{t−1}, y) = N(a_t u_y + b_t z_{t−1}, c_t), with
  - a_t = √ᾱ_t (1−α_{t−1}) / (1−ᾱ_{t−1})
  - b_t = √α_{t−1} (1−ᾱ_t) / (1−ᾱ_{t−1})
  - c_t = (1−ᾱ_t)(1−α_{t−1}) / (1−ᾱ_{t−1})
- Model (Eq. 7): p(z_t|z_{t−1}, x) = N(a_t û_θt(z_{t−1}, x) + b_t z_{t−1}, c_t) and p(z_0) = N(0, I).
  Inference is the residual chain of Eq. 3: **z_t = a_t û_θt(z_{t−1}, x) + b_t z_{t−1} + √c_t ε_t**.
- Classifier: p̂_θout(y|z_T) = softmax(Linear(z_T)) (Eq. 14).

### 2.2 Objective (Eq. 8; Algorithm 1, Eq. 61)

L_NoProp = E_{q(z_T|y)}[−log p̂_θout(y|z_T)] + D_KL(q(z_0|y) ‖ p(z_0)) + (T/2) η E_{t∼U{1,T}} [(SNR(t) − SNR(t−1)) ‖û_θt(z_{t−1}, x) − u_y‖²]

Algorithm 1 (verbatim structure):
```
for t = 1 to T do
  for each mini-batch B do
    u_yi = {W_Embed}_yi ;  sample z_{t,i} ~ N(√ᾱ_t u_yi, 1−ᾱ_t)
    L_t = (1/B)Σ[−log p̂θout(y_i|z_{T,i})] + (1/B)Σ D_KL(q(z0|y_i)‖p(z0))
          + (T/(2B)) η Σ (SNR(t)−SNR(t−1)) ‖û_θt(z_{t−1,i}, x_i) − u_yi‖²
    Update θ_t, θ_out, and W_Embed using gradient-based optimization.
```
v2 §4: "We fix T = 10 and, during each epoch, update the parameters for each time step sequentially, as outlined in Algorithm 1."
App. A.4: "in our experiments, we choose to iterate over the values of t from 1 to T instead of sampling random values."

### 2.3 Block architecture (Figure 5 left; v2 §2.3.2). Verified against Table 5 (see 1.5).

Each of the T blocks has its own parameters θ_t, including its own image encoder. The image is "broadcast" to every block.

- **Image path:** conv 32 (3×3) → ReLU → maxpool 2×2 → dropout 0.2 → conv 64 (3×3) → ReLU → dropout 0.2 → conv 128 (3×3) → ReLU → maxpool 2×2 → dropout 0.2 → flatten → FC 256 → BatchNorm. There is no ReLU after this BatchNorm, the convs are unpadded, and the flatten size is 2048 (MNIST) or 3200 (CIFAR).
- **Noised-label path, when d ≠ image dimension:** FC 256 → BN → ReLU → [FC 256 → BN → ReLU → FC 256 → BN] + skip from the first ReLU output. As drawn, there is no activation after the add.
- **Noised-label path, prototype case (d = image dimension):** "the noised label and the image are processed in the same way before concatenation". z_{t−1} is reshaped to C×H×W and goes through a separate conv path of the same structure.
- **Head:** concat (512) → FC 256 → BN → ReLU → FC 128 → BN → ReLU → FC (num classes) → softmax → **û = softmax(logits) · W_Embed**. The output is a convex combination of class embeddings.
- **Output layer:** p̂_θout = Linear(d → m) + softmax. It is shared, not per block.

### 2.4 Label-embedding variants (§2.2.1, Table 1)

| Variant | d | Init | Learned? |
|---|---|---|---|
| one-hot | m (10 or 100) | identity | no |
| dim=20 | 20 | "orthogonal matrix when possible, or randomly otherwise". 10×20 can have orthonormal rows; 100×20 cannot, so it is random. | yes |
| prototype | 784 / 3072 | "the images with the smallest median distance to all other images within the same class" | yes |

### 2.5 Backprop baseline (§4, Eq. 17–19)

- z_0 ∼ N(0, I)
- z_t = (1−α_t) z_{t−1} + α_t û_θt(z_{t−1}, x), with α_t = tanh(w_t) and w_t learnable
- ŷ = argmax p̂_θout(y|z_T)

"û_θt(z_{t−1}, x) and p̂_θout(y|z_T) have identical model structures to those in NoProp-DT." The baseline uses the same T=10, AdamW, lr, WD and epochs (Table 4).

### 2.6 Evaluation

- 3 seeds × 5 inference runs per seed. Inference is stochastic through z_0 and ε_t; the backprop baseline is also stochastic through z_0.
- Train and test accuracy are both reported.

### 2.7 Ambiguities and the choices we recommend

| # | Ambiguity (paper wording) | Recommended choice | Why |
|---|---|---|---|
| A1 | **Cosine schedule form.** "we use a fixed cosine noise schedule" is the only statement; there are no formula, offset or clipping. With the reversed index, ᾱ_T must be close to 1 and ᾱ_0 close to 0. | Nichol–Dhariwal cosine on the reversed grid: ᾱ_t = f(1 − t/T), where f(u) = cos²(((u+s)/(1+s))·π/2) / cos²((s/(1+s))·π/2) and s = 0.008. Clip ᾱ to [1e-5, 0.999]. This gives ᾱ = [0, .024, .094, .203, .341, .494, .648, .787, .899, .972, .999] for t = 0..10, and α_{t} = ᾱ_{t}/ᾱ_{t+1} with α_T = ᾱ_T. | This is the standard "cosine schedule". The unclipped value ᾱ_T = 1 gives SNR(T) = ∞ and c_T = 0. The clip is an explicit, logged deviation. Ablation P4 also runs a 0.9999 clip. |
| A2 | **SNR weights are extremely uneven.** With A1, (SNR(t)−SNR(t−1)) for t = 1..10 = [0.025, 0.079, 0.151, 0.262, 0.459, 0.861, 1.86, 5.18, 26.0, 964]. The last block's weight is set entirely by the clip. | Use Eq. 61 literally: weight = η·(T/2)·ΔSNR(t), with η = 0.1. Log the per-block loss. | For one-hot embeddings θ_t receives gradient only from its own weighted MSE, and AdamW is nearly invariant to a constant loss scale (decoupled WD). The weight therefore mainly affects the *shared* W_Embed and θ_out in the learned-embedding variants. Report this explicitly. |
| A3 | **Input to block t.** Alg. 1 samples z_t but the loss uses z_{t−1} ("Sample z_{t,i}" vs "û_θt(z_{t−1,i}, x_i)"). | Sample z_{t−1} ∼ q(z_{t−1}\|y) = N(√ᾱ_{t−1} u_y, 1−ᾱ_{t−1}) and feed it to block t. | This is consistent with Eq. 8 and Eq. 3: block t maps z_{t−1} to z_t. Block 1 therefore sees pure noise (ᾱ_0 ≈ 0) and is effectively a plain image classifier. |
| A4 | **CE term input.** Alg. 1 uses −log p̂_θout(y\|z_{T,i}), with z_T sampled from q(z_T\|y). It is not taken from the inference chain. | Sample a fresh z_T ∼ q(z_T\|y) each step and apply CE to θ_out (and W_Embed). Add this term at every block's step, as in Alg. 1. | Literal reading. θ_out is then trained on near-clean targets (ᾱ_T = 0.999), not on chain outputs. This is a possible train/test mismatch, and we will report it. |
| A5 | **KL term.** D_KL(q(z_0\|y) ‖ N(0, I)) is constant for one-hot embeddings. For learned embeddings it equals ½ᾱ_0‖u_y‖² plus a constant. | Implement it in closed form. With ᾱ_0 ≈ 0 it is ≈ 0. Keep it for fidelity. | Literal reading. |
| A6 | **Epoch definition and optimiser.** The paper says "during each epoch, update the parameters for each time step sequentially". It does not say whether there is one optimiser or one per block. | One epoch = for t in 1..T: one full pass over the shuffled training set updating θ_t, θ_out and W_Embed. Use one AdamW per block for θ_t, plus one shared AdamW for θ_out and W_Embed. | With a single AdamW, `zero_grad(set_to_none=False)` would let momentum and weight decay keep moving idle blocks. Per-block optimisers make "trained independently" exact. Compute per epoch is then T block-passes per sample, which matches backprop's T block-forwards plus T block-backwards. |
| A7 | **Data preprocessing and augmentation.** v1: "we do not apply any data augmentation"; v2 removed this sentence. Normalisation is never stated. | No augmentation. Scale pixels to [0, 1], then standardise with the training-set per-channel mean and std. Use the standard train/test splits and no validation split. | v1 is the only explicit statement, and v2 does not contradict it. Standardisation is a conventional default. Prototypes live in the same normalised space. |
| A8 | **Which epoch is reported.** Best or final is not stated. | Report the **final epoch** (no test-set selection). Also log test accuracy every k epochs so the curves are available. | Avoids optimistic selection. |
| A9 | **Inference noise.** The paper says "5 inference runs per seed". The inference rule is Eq. 3 with √c_t ε; there is no deterministic variant. | Use Eq. 3 with noise and 5 independent runs. Report per-seed means, seed-level mean ± SD (n = 3), and the paper-style 15-value SE for comparability. | Fidelity, plus honest uncertainty. |
| A10 | **BN and dropout at inference.** Not stated. | `eval()` mode: BN running statistics and no dropout. Use the same for the train-accuracy pass. | Standard practice. |
| A11 | **Backprop baseline loss and initialisation.** Only the forward pass is given. The paper does not say whether CE is the only loss, nor give the w_t initialisation. | Loss = CE on p̂_θout(y\|z_T) only. w_t is initialised to atanh(0.5), i.e. α_t = 0.5. Learned embeddings are trained through CE. A single AdamW is used. | It is the minimal end-to-end objective. The w_t initialisation is a free choice; we will log it and run a sensitivity check with w = 0. *Note:* w = 0 gives α = 0, so the blocks would initially be unused. |
| A12 | **Prototype init cost and definition.** "smallest median distance to all other images within the same class". | Exact medoid-by-median over the full training class, using normalised pixels and L2 distance, computed blockwise with torch.cdist. The cost is 6000² × 784 for MNIST and 5000² × 3072 for CIFAR, which is fine on a runner. | Literal reading. |
| A13 | **Posterior head σ (Eq. 16).** σ is unspecified. | Use the Table 1 default softmax head (Eq. 14). The posterior head is used only in an optional ablation, with σ = 1. | Table 1 uses softmax ("The first, as described earlier"). |
| A14 | **dim=20 init scale.** "orthogonal ... or randomly". | `nn.init.orthogonal_` (unit-norm rows) for m ≤ d. For m > d, N(0, 1/d). | Simplest reading. |
| A15 | **Train accuracy evaluation.** Not described. | One inference run over the full training set at the final epoch, in eval mode. | 5 runs over 60k images × 10 blocks is costly on CPU. |
| A16 | **Seeds and data order.** Not given. | Seeds 0, 1, 2. The seed controls init, data order, noise draws and dropout. Inference seeds are 1000+k. | Reproducibility. |

---

## 3. Prior art

### 3.1 Official code

None found. The PMLR page lists no code, and no repository by the authors was found on GitHub or by web search (2026-12-07).

### 3.2 Unofficial implementations

Information comes from READMEs and logs only. **All numbers are unverified**: we did not run these repositories.

| Repo (stars, last push) | What it implements | Accuracies claimed (unverified) | Fidelity notes |
|---|---|---|---|
| [Sid3503/NoProp](https://github.com/Sid3503/NoProp) (70★, Apr 2025) | Notebook. Denoising MLPs per step with a linear α schedule `linspace(1.0, 0.1, T)`, plain MSE, DDPM-style reverse update and argmax of z. | None in the README | The README calls itself "Official implementation", but the repository is not by the paper's authors. Uses the DDPM index convention, not the paper's SNR-weighted loss, schedule or inference. |
| [yhgon/NoProp](https://github.com/yhgon/NoProp) (29★, May 2025) | NoProp-**CT** only, with ResNet-18/50/152 backbones (not the paper's CNN), Euler/Heun inference. | Logs: MNIST, 200 ep, Euler T=100 → 98.53%. CIFAR-10 ResNet-18, 400 ep → 83.91%. CIFAR-100 → 37.38–38.67% (Heun T=20–80). | Different architecture; CT only; single run. |
| [anindex/noprop](https://github.com/anindex/noprop) (13★, May 2025) | DT, CT and FM in a small package with examples. "I do not guarantee my implementation is correct." | None | The DT "cosine" schedule is α_t = cos²(t/T·π/2) followed by cumprod, which is not the standard form. DT inference sets z = û directly (Eq. 3 is not used). |
| [vpuhoff/noprop-dt-mnist-pytorch](https://github.com/vpuhoff/noprop-dt-mnist-pytorch) (18★) | NoProp-DT on MNIST with **deliberate deviations**: blocks predict the noise ε instead of u_y, the classifier sees the predicted û_T, DDPM-like inference, LR 0.01 + cosine annealing, grad clipping, Optuna HPO, early stopping. | MNIST best test **99.01%**, about epoch 80, single run. "Reproducing the high accuracy reported in the paper using the method as described (predicting u_y) was unsuccessful in this implementation." | This is the only explicit report that the method as described failed. The evidence is anecdotal: one run, no shared failing configuration. |
| [dimarkov/nullaprop](https://github.com/dimarkov/nullaprop) (6★, Oct 2025) | JAX/Equinox port of a CT variant, "inspired by" yhgon. | The README benchmark table (MNIST "99.4%" vs BP "99.5%", 0.49 vs 0.87 GB) is **commented out** and marked "To be updated". The memory numbers equal the paper's Table 3, so they are evidently copied. | Treat as no results. |
| [ivanbrillo/NoProp](https://github.com/ivanbrillo/NoProp) (2★, Feb 2026) | MNIST notebook: 2-conv encoder (32-d features), T=10, Adam 1e-3, SNR-weighted MSE, detached z between blocks. Also a time-series autoencoder extension. | MNIST test 98.15% after 5 epochs, single run. | Smaller architecture; few epochs. |

Other repositories found by name only and not surveyed: DanielHalachev/NoProp, ANKITSANJYAL/NoPropagation, myazdani/noprop-mnist, bayesianempirimancer/jax-noprop, JaimeCasanovaCodes/DRTP-NOPROP-C, JaberQezelbash/NoPropBalance. A web result pointed to QidiLiu/NoProp_Reproduction, but that repository returns 404.

### 3.3 Follow-up papers and reviews that run NoProp

- **Ye & Tang, "Learning without Global Backpropagation via Synergistic Information Distillation"**, [arXiv 2510.03273](https://arxiv.org/abs/2510.03273), Sep 2025.
  - Runs NoProp as a baseline on its own VGG-style "SimpleCNN" with an MLP-module stack. This is *not* the NoProp architecture. 100 epochs, mean ± std over 3 seeds (their Table 1).
  - NoProp: CIFAR-10 **84.18 ± 0.33**, CIFAR-100 **35.69 ± 0.59**, Tiny-ImageNet **2.80 ± 0.25**.
  - BP: 84.32 ± 0.45, 51.81 ± 0.52 and 34.51 ± 0.61 respectively.
  - Reading: parity on CIFAR-10, a large deficit on CIFAR-100, and failure on Tiny-ImageNet. The NoProp variant and hyperparameters used are not specified in what we read.
- **Kapš, Bertalanič, Fortuna, "Backpropagation-free Deep Learning for Time-Series Classification"**, [arXiv 2610.41805](https://arxiv.org/abs/2610.41805), Oct 2026.
  - NoProp adapted to 112 UCR univariate time-series datasets. DFA, DRTP and NoProp reach mean F1 0.76–0.79.
  - NoProp "reduces peak memory by 38% at the cost of 48% longer training". Only the abstract was read.
- **OpenReview:** no OpenReview page or public reviews were found for the CoLLAs 2025 paper.

### 3.4 Does a rigorous replication already exist?

**No.** We found no multi-seed replication of NoProp-DT in the paper's own architecture and protocol (Fig. 5 blocks, Table 4 hyperparameters) with a matched backprop baseline, whether as a paper, a repository or a review.
- The closest is SID's 3-seed baseline. It uses a different architecture, does not specify the variant, and partly contradicts the paper on CIFAR-100.
- The community repositories are single-run, mostly use other variants (CT) or other architectures, or modify the method.
- One repository reports failure of the method as described.

---

## 4. Experiment plan (GitHub Actions CPU)

### 4.1 Infrastructure

The infrastructure follows the conventions of `grok-replication`.

**Workflows and plans**
- `reproduce.yml` uses `workflow_dispatch` with inputs `plan`, `jobs` and `resume_run_id`.
- Plans are JSON files in `.github/plans/`.

**Concurrency limits**
- `max-parallel: 2`.
- Concurrency group per plan/job/resume with `cancel-in-progress: true`.
- `timeout-minutes: 30`, with an inner budget of about 22 minutes of training.
- Queued and pending runs count toward the cap of 2.

**Checkpointing**
- Every shard saves a checkpoint (model, all optimisers, all RNG states, epoch, block index t within the epoch, batch index, data-order permutation) to an artifact.
- The next dispatch resumes from that artifact.
- Resume is tested for bit-exactness: N steps straight must equal N/2 steps + resume + N/2 steps. This test is a local smoke test on MNIST subsets.

**Pinned environment**
- Python 3.12, `torch`/`torchvision` CPU wheels at a fixed version, `OMP_NUM_THREADS=4`, with the lscpu output logged.

**Data**
- Datasets are downloaded on the runner only, via torchvision, with checksums logged. Nothing is downloaded to `/home`.

**Chaining**
- A shard may re-dispatch the next shard with `gh workflow run`. Events triggered by GITHUB_TOKEN do start new runs for `workflow_dispatch`.
- It does so only if fewer than 2 runs of this repository are queued, pending or running. Otherwise a human or agent dispatches later.

### 4.2 Cost basis

This was measured locally and is an *upper-bound proxy*. Runner speed must be measured first with a `timing` plan.

Setup: an i7-1065G7 laptop at `nice 19`, `taskset -c 0,1`, 2 threads, torch 2.15 CPU. One Fig. 5 block, batch 128, forward + backward + AdamW:
- MNIST: **0.34 s/step**
- CIFAR: **0.37 s/step**
- Eval forward: 0.06 s (MNIST) and 0.12 s (CIFAR) per block-batch

Our assumption is that a 4-vCPU runner is 1.5–2× faster, at about 0.17–0.25 s per block-step.

Cost per epoch is about the same for both methods. NoProp does T × (batches) block-steps; backprop does (batches) steps through T blocks.

| Dataset | Block-steps / epoch | Est. min / epoch (runner) | Paper epochs | Runner-h per run (full) | 6 runs (3 seeds × {NoProp, BP}) |
|---|---|---|---|---|---|
| MNIST (one-hot) | 469 × 10 | 13–20 | 100 | 22–33 | 130–200 h |
| CIFAR-10 (one-hot) | 391 × 10 | 12–19 | 150 | 30–47 | 180–280 h |
| CIFAR-100 (one-hot) | 391 × 10 | 12–19 | 150 | 30–47 | 180–280 h |

- The full protocol for P1–P3 is about 500–760 runner-hours. At ≤ 2 concurrent jobs that is about 10–16 days of uninterrupted wall-clock, more with the shared queue, and roughly 1,300–2,000 shards of 25 minutes.
- Public-repo minutes are free, so the limits are concurrency and politeness toward the ~16 other projects, not money.
- Prototype embeddings roughly double the block cost (a second conv path).

**Key enabler:** the LR is constant (no schedule in Table 4), so a run stopped at epoch E is an exact prefix of the paper's run. Reduced-budget results are therefore honest intermediate states of the full protocol and can be extended later from the same checkpoints.

### 4.3 Prioritised plan

| Priority | Experiment | Budget | Est. runner-h | Wall-clock @2 |
|---|---|---|---|---|
| P0 | `timing` plan: 50 steps per dataset × method on a runner; resume bit-exactness check | – | < 1 | < 1 h |
| **P1** | MNIST, one-hot, NoProp-DT × 3 seeds + backprop × 3 seeds | Stage A: **25 epochs** (all 6 runs). Stage B: extend to 100 epochs. | A: 33–50; B: +100–150 | A: ~1 day; B: +2–3 days |
| **P2** | CIFAR-10, one-hot, same 6 runs | Stage A: **40 epochs**. Stage B: extend to 150. | A: 50–75; B: +130–200 | A: 1–1.5 days; B: +3–4 days |
| **P3** | CIFAR-100, one-hot, same 6 runs | Stage A: **40 epochs**. Stage B: extend to 150. | A: 50–75; B: +130–200 | as P2 |
| **P4a** | Label embedding: dim=20 and prototype, NoProp-DT + BP, 3 seeds, **MNIST** (and CIFAR-10 prototype if budget allows) | 25 epochs | 60–120 | 1.5–2.5 days |
| **P4b** | T ∈ {5, 20} (vs T=10 from P1), NoProp-DT + BP, 3 seeds, MNIST | 25 epochs | 45–70 (T=20 costs 2×) | 1–1.5 days |
| P4c | Schedule-clip sensitivity (ᾱ_T ∈ {0.999, 0.9999}) and BP α-init sensitivity; 1–3 seeds, MNIST | 10 epochs | 10–20 | < 1 day |
| P5 (optional) | Softmax vs posterior head (Fig. 6); CPU memory proxy (Table 3) | small | 5–10 | – |

Out of scope: NoProp-CT, NoProp-FM, adjoint (Table 1 continuous-time rows, Fig. 4) and Tiny ImageNet (Table 2). CT/FM needs 500–1000 epochs with T=1000-step inference, which is infeasible on this CPU budget. These will be reported as **not run (budget)**, never as not reproduced.

Order: P0 → P1-A → P2-A → P3-A → P4a/b → the Stage-B extensions, run in the background as the queue allows, MNIST first.

Logging per run: per-epoch train loss per block, the CE term, the embedding norm, test accuracy (1 inference run) every 5 epochs, and wall-time per epoch. At the stage end: 5 test inference runs and 1 train-set run.

### 4.4 How reduced epochs limit conclusions

- **Stage-A verdicts are at a matched epoch budget E < paper epochs.** They can say "at E epochs NoProp-DT is within / below / above BP". They cannot confirm or refute the paper's final numbers.
- **Neither direction is safe at Stage A:**
  - BP without augmentation reaches ≈100% train accuracy early and can then plateau or overfit, so its early test accuracy may be at or above its epoch-150 value.
  - NoProp-DT's train accuracy is still rising at epoch 150 (95% on CIFAR-10 in the paper), so its Stage-A gap may shrink by epoch 150.
  - We will therefore show full accuracy-vs-epoch curves for both and not extrapolate.
- **MNIST at 25 epochs** is likely close to saturation for both methods, but the claimed differences (≤ 0.1 pt) are below what 3 seeds can resolve. The MNIST verdict can at most be "comparable (difference within seed noise)".
- **Verdict categories** (as in grok-replication):
  - *Reproduced* or *Not reproduced*, only at the paper's full budget.
  - *Consistent at reduced budget* or *Inconsistent at reduced budget*.
  - *Not run (budget)*.
  - A failure to match because of an unresolved ambiguity (A1–A16) is reported as such, with the sensitivity runs (P4c) as evidence. It is not reported as a refutation.
- **Statistics:** seed-level mean ± SD and the paper-style 15-value SE. Paired by seed (same data order and init seed across methods where meaningful), with the difference NoProp − BP reported with a t-interval on n = 3 and the caveat that n = 3 is weak.
