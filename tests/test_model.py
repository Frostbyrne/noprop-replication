import math
import torch
import torch.nn.functional as F
from noprop.model import Net, noprop_block_loss
from noprop.schedule import cosine_schedule


def nblock(net):
    return sum(p.numel() for p in net.blocks[0].parameters())


def test_param_counts_match_table5():
    # one block, as counted in paper Table 5
    assert round(nblock(Net(1, 28, 10, 1)) / 1e6, 2) == 0.92
    assert round(nblock(Net(3, 32, 10, 1)) / 1e6, 3) == 1.215
    assert round(nblock(Net(3, 32, 100, 1)) / 1e6, 2) == 1.25
    assert round(nblock(Net(3, 32, 100, 1, embed="dim")) / 1e6, 2) == 1.23


def _batch(B=16, m=10):
    g = torch.Generator().manual_seed(0)
    return torch.randn(B, 1, 28, 28, generator=g), torch.randint(0, m, (B,), generator=g)


def test_block_loss_matches_manual():
    torch.manual_seed(0)
    net = Net(1, 28, 10, 10)
    s = cosine_schedule(10)
    x, y = _batch()
    for t in (1, 5, 10):
        torch.manual_seed(42)
        loss, parts = noprop_block_loss(net, s, t, x, y, eta=0.1)
        # manual recomputation with the same RNG draws
        torch.manual_seed(42)
        u = torch.eye(10)[y]
        zp = s.alpha_bar[t - 1].sqrt() * u + (1 - s.alpha_bar[t - 1]).sqrt() * torch.randn_like(u)
        uh = net.blocks[t - 1](zp, x, net.W_embed)
        mse = ((uh - u) ** 2).sum(1).mean()
        zT = s.alpha_bar[10].sqrt() * u + (1 - s.alpha_bar[10]).sqrt() * torch.randn_like(u)
        ce = F.cross_entropy(net.out(zT), y)
        q = torch.distributions.Normal(s.alpha_bar[0].sqrt() * u, (1 - s.alpha_bar[0]).sqrt())
        kl = torch.distributions.kl_divergence(q, torch.distributions.Normal(0., 1.)).sum(1).mean()
        manual = ce + kl + 0.5 * 10 * 0.1 * s.snr_diff(t) * mse
        assert torch.allclose(loss, manual, rtol=1e-5, atol=1e-6), (t, loss, manual)
        assert torch.allclose(parts["kl"], kl, rtol=1e-4, atol=1e-7)


def test_block_output_is_convex_combination_of_embeddings():
    torch.manual_seed(0)
    net = Net(1, 28, 10, 2, embed="dim")
    x, _ = _batch()
    u = net.blocks[0](torch.randn(16, 20), x, net.W_embed)
    # u = p @ W with p on the simplex => least-squares coefficients sum to 1 and are >= 0
    p = torch.linalg.lstsq(net.W_embed.detach().T, u.detach().T).solution.T
    assert torch.allclose(p.sum(1), torch.ones(16), atol=1e-4)
    assert (p > -1e-4).all()


def _grad_owners(net):
    owners = set()
    for name, p in net.named_parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            owners.add(name.split(".")[1] if name.startswith("blocks.") else name.split(".")[0])
    return owners


def test_gradient_isolation_between_blocks():
    s = cosine_schedule(5)
    x, y = _batch()
    for embed in ("onehot", "dim"):
        torch.manual_seed(0)
        net = Net(1, 28, 10, 5, embed=embed)
        net.train()
        for t in range(1, 6):
            net.zero_grad(set_to_none=True)
            loss, _ = noprop_block_loss(net, s, t, x, y, 0.1)
            loss.backward()
            owners = _grad_owners(net)
            expect = {str(t - 1), "out"} | ({"W_embed"} if embed == "dim" else set())
            assert owners == expect, (embed, t, owners)
            for k, b in enumerate(net.blocks):
                if k != t - 1:
                    assert all(p.grad is None for p in b.parameters())


def test_training_step_leaves_other_blocks_bitwise_unchanged():
    torch.manual_seed(0)
    s = cosine_schedule(4)
    net = Net(1, 28, 10, 4)
    opts = [torch.optim.AdamW(net.block_params(t), lr=1e-3, weight_decay=1e-3) for t in range(1, 5)]
    shared = torch.optim.AdamW(net.shared_params(), lr=1e-3, weight_decay=1e-3)
    x, y = _batch()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    for o in opts + [shared]:
        o.zero_grad(set_to_none=True)
    loss, _ = noprop_block_loss(net, s, 3, x, y, 0.1)
    loss.backward()
    opts[2].step(); shared.step()
    after = net.state_dict()
    for k in before:
        changed = not torch.equal(before[k], after[k])
        if k.startswith("blocks.2.") and "num_batches_tracked" not in k and "running" not in k and k.endswith(("weight", "bias")):
            assert changed, k
        if k.startswith(("blocks.0.", "blocks.1.", "blocks.3.")):
            assert not changed, k  # includes BN running stats: other blocks never ran forward


def test_inference_shapes_and_flow():
    torch.manual_seed(0)
    s = cosine_schedule(10)
    for embed, d in (("onehot", 10), ("dim", 20)):
        net = Net(1, 28, 10, 10, embed=embed).eval()
        x, y = _batch()
        g = torch.Generator().manual_seed(1)
        out = net.noprop_infer(x, s, g)
        assert out.shape == (16, 10) and torch.isfinite(out).all()
        # stochastic: different noise seeds give different z (not necessarily different argmax)
        out2 = net.noprop_infer(x, s, torch.Generator().manual_seed(2))
        assert not torch.equal(out, out2)
        out3 = net.noprop_infer(x, s, torch.Generator().manual_seed(1))
        assert torch.equal(out, out3)
    # backprop baseline: end-to-end gradient reaches every block and alpha
    net = Net(1, 28, 10, 4).train()
    x, y = _batch()
    F.cross_entropy(net.bp_forward(x), y).backward()
    assert {"0", "1", "2", "3", "out", "w"} <= _grad_owners(net)
    assert torch.allclose(torch.tanh(Net(1, 28, 10, 3).w), torch.full((3,), 0.5))


def test_prototype_variant_runs():
    torch.manual_seed(0)
    s = cosine_schedule(3)
    from noprop.data import prototypes
    x, y = _batch(64)
    pr = prototypes(x, y, 10)
    assert pr.shape == (10, 784)
    net = Net(1, 28, 10, 3, embed="prototype", prototypes=pr)
    loss, _ = noprop_block_loss(net, s, 2, x, y, 0.1)
    loss.backward()
    assert net.noprop_infer(x, s).shape == (64, 10)
