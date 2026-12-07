"""NoProp-DT blocks (paper Fig. 5, left) and the matched backprop baseline.

Parameter count of ONE block matches paper Table 5 (0.920M MNIST, 1.215M
CIFAR-10, 1.250M CIFAR-100 for one-hot), which pins down unpadded 3x3 convs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """conv32-relu-pool-drop, conv64-relu-drop, conv128-relu-pool-drop, flatten, FC256, BN (no ReLU)."""

    def __init__(self, in_ch: int, hw: int, p_drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(p_drop),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.Dropout(p_drop),
            nn.Conv2d(64, 128, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(p_drop),
            nn.Flatten(),
        )
        s = ((hw - 2) // 2 - 4) // 2
        self.flat = 128 * s * s
        self.fc = nn.Linear(self.flat, 256)
        self.bn = nn.BatchNorm1d(256)

    def forward(self, x):
        return self.bn(self.fc(self.net(x)))


class LabelEncoder(nn.Module):
    """FC256-BN-ReLU -> [FC256-BN-ReLU-FC256-BN] + skip (no activation after the add)."""

    def __init__(self, d: int):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU())
        self.res = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.BatchNorm1d(256))

    def forward(self, z):
        h = self.inp(z)
        return h + self.res(h)


class Block(nn.Module):
    """u_hat_t(z_{t-1}, x) = softmax(head([img(x), lab(z)])) @ W_embed."""

    def __init__(self, in_ch: int, hw: int, d: int, m: int, prototype: bool):
        super().__init__()
        self.in_ch, self.hw, self.prototype = in_ch, hw, prototype
        self.img = ImageEncoder(in_ch, hw)
        # prototype case: "the noised label and the image are processed in the same way"
        self.lab = ImageEncoder(in_ch, hw) if prototype else LabelEncoder(d)
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, m),
        )

    def forward(self, z, x, W_embed):
        zl = z.view(-1, self.in_ch, self.hw, self.hw) if self.prototype else z
        h = torch.cat([self.img(x), self.lab(zl)], dim=1)
        return F.softmax(self.head(h), dim=1) @ W_embed


class Net(nn.Module):
    """T independent blocks, a shared label embedding W_embed (m x d) and output layer p_out = Linear(d, m)."""

    def __init__(self, in_ch: int, hw: int, m: int, T: int, embed: str = "onehot",
                 embed_dim: int = 20, prototypes: torch.Tensor | None = None,
                 bp_alpha_init: float = 0.5):
        super().__init__()
        self.T, self.m, self.embed_kind = T, m, embed
        if embed == "onehot":
            d = m
            W = torch.eye(m)
            learn = False
        elif embed == "dim":
            d = embed_dim
            W = torch.empty(m, d)
            if m <= d:
                nn.init.orthogonal_(W)
            else:
                nn.init.normal_(W, std=1 / math.sqrt(d))
            learn = True
        elif embed == "prototype":
            d = in_ch * hw * hw
            assert prototypes is not None and prototypes.shape == (m, d)
            W = prototypes.clone().float()
            learn = True
        else:
            raise ValueError(embed)
        self.d = d
        self.W_embed = nn.Parameter(W, requires_grad=learn)
        self.blocks = nn.ModuleList([Block(in_ch, hw, d, m, embed == "prototype") for _ in range(T)])
        self.out = nn.Linear(d, m)
        # backprop baseline only: alpha_t = tanh(w_t) (Eq. 18); unused by NoProp.
        self.w = nn.Parameter(torch.full((T,), math.atanh(bp_alpha_init)) if bp_alpha_init > 0 else torch.zeros(T))

    def block_params(self, t: int):
        """Parameters of block t (1-based)."""
        return list(self.blocks[t - 1].parameters())

    def shared_params(self):
        ps = list(self.out.parameters())
        if self.W_embed.requires_grad:
            ps.append(self.W_embed)
        return ps

    # ---- backprop baseline forward (Eq. 17-19) ----
    def bp_forward(self, x, generator=None):
        z = torch.randn(x.shape[0], self.d, generator=generator)
        alpha = torch.tanh(self.w)
        for t in range(1, self.T + 1):
            u = self.blocks[t - 1](z, x, self.W_embed)
            z = (1 - alpha[t - 1]) * z + alpha[t - 1] * u
        return self.out(z)

    # ---- NoProp-DT inference (Eq. 3) ----
    @torch.no_grad()
    def noprop_infer(self, x, sched, generator=None):
        z = torch.randn(x.shape[0], self.d, generator=generator)
        for t in range(1, self.T + 1):
            u = self.blocks[t - 1](z, x, self.W_embed)
            z = sched.a[t] * u + sched.b[t] * z + sched.c[t].sqrt() * torch.randn(z.shape, generator=generator)
        return self.out(z)


def noprop_block_loss(net: Net, sched, t: int, x, y, eta: float):
    """Algorithm 1 loss L_t for block t (1-based). Returns (total, parts dict).

    L_t = mean CE(p_out(y | z_T)), z_T ~ q(z_T|y)
        + mean KL(q(z_0|y) || N(0, I))
        + (T/2) * eta * (SNR(t) - SNR(t-1)) * mean ||u_hat_t(z_{t-1}, x) - u_y||^2,  z_{t-1} ~ q(z_{t-1}|y)
    """
    T = net.T
    u_y = net.W_embed[y]
    ab_prev = sched.alpha_bar[t - 1]
    z_prev = ab_prev.sqrt() * u_y + (1 - ab_prev).sqrt() * torch.randn_like(u_y)
    u_hat = net.blocks[t - 1](z_prev, x, net.W_embed)
    mse = ((u_hat - u_y) ** 2).sum(1).mean()
    w = 0.5 * T * eta * sched.snr_diff(t)
    ab_T = sched.alpha_bar[T]
    z_T = ab_T.sqrt() * u_y + (1 - ab_T).sqrt() * torch.randn_like(u_y)
    ce = F.cross_entropy(net.out(z_T), y)
    ab0 = sched.alpha_bar[0]
    kl = 0.5 * (ab0 * (u_y ** 2).sum(1) + net.d * (-ab0 - torch.log1p(-ab0))).mean()
    total = ce + kl + w * mse
    return total, {"mse": mse.detach(), "ce": ce.detach(), "kl": kl.detach(), "weighted_mse": (w * mse).detach()}
