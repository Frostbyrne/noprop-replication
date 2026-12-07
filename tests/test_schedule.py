import torch
from noprop.schedule import cosine_schedule


def test_alpha_bar_values_and_monotone():
    s = cosine_schedule(10)
    expect = [0, .024, .094, .203, .341, .494, .648, .787, .899, .972, .999]
    assert torch.allclose(s.alpha_bar, torch.tensor(expect), atol=1.5e-3)
    assert (s.alpha_bar[1:] > s.alpha_bar[:-1]).all()
    assert abs(s.alpha_bar[10].item() - 0.999) < 1e-7  # clip active at the clean end
    # alpha_bar_t = prod_{s>=t} alpha_s
    for t in range(11):
        assert torch.allclose(s.alpha[t:].prod(), s.alpha_bar[t], rtol=1e-5)


def test_snr_diff_weights():
    s = cosine_schedule(10)
    w = [s.snr_diff(t) for t in range(1, 11)]
    expect = [0.025, 0.079, 0.151, 0.262, 0.459, 0.861, 1.86, 5.18, 26.0, 964]
    for a, b in zip(w, expect):
        assert abs(a - b) / b < 0.03, (w, expect)
    assert all(x > 0 for x in w)


def test_posterior_coefficients_preserve_marginals():
    # if z_{t-1} ~ q(z_{t-1}|y) then a_t u + b_t z_{t-1} + sqrt(c_t) eps ~ q(z_t|y)
    for T in (5, 10, 20):
        s = cosine_schedule(T)
        for t in range(1, T + 1):
            ab, abp = s.alpha_bar[t].double(), s.alpha_bar[t - 1].double()
            a, b, c = s.a[t].double(), s.b[t].double(), s.c[t].double()
            assert abs(a + b * abp.sqrt() - ab.sqrt()) < 1e-5
            assert abs(b ** 2 * (1 - abp) + c - (1 - ab)) < 1e-5
            assert c > 0


def test_clip_option():
    s = cosine_schedule(10, clip_max=0.9999)
    assert abs(s.alpha_bar[10].item() - 0.9999) < 1e-6
    assert s.snr_diff(10) > 9000
