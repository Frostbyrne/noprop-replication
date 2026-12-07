"""Noise schedule for NoProp-DT (SPEC A1).

Index convention (paper Eq. 5-6): z_0 is pure noise, z_T is the clean end.
alpha_bar_t = prod_{s=t}^{T} alpha_s, so alpha_bar is increasing in t and
SNR(t) = alpha_bar_t / (1 - alpha_bar_t) is increasing in t.

The paper only says "a fixed cosine noise schedule". We use the
Nichol-Dhariwal cosine on the reversed grid u = 1 - t/T with s = 0.008 and
clip alpha_bar to [clip_min, clip_max] (unclipped alpha_bar_T = 1 would give
SNR(T) = inf and c_T = 0). See DEVIATIONS.md D1.
"""
from dataclasses import dataclass
import math

import torch


@dataclass
class Schedule:
    T: int
    alpha_bar: torch.Tensor  # (T+1,), index 0..T
    alpha: torch.Tensor      # (T+1,), alpha_t with alpha_bar_t = prod_{s>=t} alpha_s
    snr: torch.Tensor        # (T+1,)
    a: torch.Tensor          # (T+1,), entries 1..T used (posterior / inference coefs, Eq. 3)
    b: torch.Tensor
    c: torch.Tensor

    def snr_diff(self, t: int) -> float:
        """SNR(t) - SNR(t-1) for t in 1..T (weight of block t's loss)."""
        return float(self.snr[t] - self.snr[t - 1])


def cosine_schedule(T: int, s: float = 0.008, clip_min: float = 1e-5, clip_max: float = 0.999) -> Schedule:
    t = torch.arange(T + 1, dtype=torch.float64)
    u = 1.0 - t / T
    f = torch.cos(((u + s) / (1 + s)) * math.pi / 2) ** 2 / math.cos((s / (1 + s)) * math.pi / 2) ** 2
    abar = f.clamp(clip_min, clip_max)
    alpha = torch.empty_like(abar)
    alpha[T] = abar[T]
    alpha[:T] = abar[:T] / abar[1:]
    snr = abar / (1 - abar)
    a = torch.zeros_like(abar)
    b = torch.zeros_like(abar)
    c = torch.zeros_like(abar)
    for k in range(1, T + 1):
        # q(z_t | z_{t-1}, y) = N(a_t u_y + b_t z_{t-1}, c_t)   (Eq. 6 / App. A.3)
        a[k] = abar[k].sqrt() * (1 - alpha[k - 1]) / (1 - abar[k - 1])
        b[k] = alpha[k - 1].sqrt() * (1 - abar[k]) / (1 - abar[k - 1])
        c[k] = (1 - abar[k]) * (1 - alpha[k - 1]) / (1 - abar[k - 1])
    f32 = lambda x: x.to(torch.float32)
    return Schedule(T, f32(abar), f32(alpha), f32(snr), f32(a), f32(b), f32(c))
