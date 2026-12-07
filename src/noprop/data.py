"""Datasets as in-memory tensors (no augmentation; per-channel standardisation with train stats; SPEC A7)."""
import hashlib

import torch

INFO = {  # name: (channels, hw, classes)
    "mnist": (1, 28, 10),
    "cifar10": (3, 32, 10),
    "cifar100": (3, 32, 100),
    "synthetic": (1, 28, 10),
}


def _to_tensor(ds):
    import numpy as np
    data = ds.data
    if isinstance(data, torch.Tensor):  # MNIST: uint8 (N,28,28)
        x = data.float().unsqueeze(1) / 255.0
    else:  # CIFAR: numpy uint8 (N,32,32,3)
        x = torch.from_numpy(np.asarray(data)).permute(0, 3, 1, 2).float() / 255.0
    y = torch.as_tensor(ds.targets, dtype=torch.long)
    return x, y


def synthetic(n_train=512, n_test=256, seed=123):
    """Tiny learnable 10-class 1x28x28 dataset for local smoke tests (no downloads)."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn(10, 1, 28, 28, generator=g)
    def make(n):
        y = torch.randint(0, 10, (n,), generator=g)
        x = protos[y] + 1.5 * torch.randn(n, 1, 28, 28, generator=g)
        return x, y
    return make(n_train), make(n_test)


def load(name: str, root: str = "data"):
    """Returns (xtr, ytr), (xte, yte), info dict with sha256 of the raw tensors."""
    if name == "synthetic":
        (xtr, ytr), (xte, yte) = synthetic()
    else:
        import torchvision
        cls = {"mnist": torchvision.datasets.MNIST, "cifar10": torchvision.datasets.CIFAR10,
               "cifar100": torchvision.datasets.CIFAR100}[name]
        xtr, ytr = _to_tensor(cls(root, train=True, download=True))
        xte, yte = _to_tensor(cls(root, train=False, download=True))
    h = hashlib.sha256()
    for t in (xtr, ytr, xte, yte):
        h.update(t.contiguous().numpy().tobytes())
    mean = xtr.mean(dim=(0, 2, 3), keepdim=True)
    std = xtr.std(dim=(0, 2, 3), keepdim=True)
    xtr = (xtr - mean) / std
    xte = (xte - mean) / std
    info = {"n_train": len(ytr), "n_test": len(yte), "sha256_raw": h.hexdigest(),
            "mean": mean.flatten().tolist(), "std": std.flatten().tolist()}
    return (xtr, ytr), (xte, yte), info


def prototypes(x, y, m, chunk=1000):
    """Per class, the training image with the smallest median L2 distance to all others in the class (SPEC A12)."""
    out = []
    for c in range(m):
        xc = x[y == c].flatten(1)
        med = torch.empty(len(xc))
        for i in range(0, len(xc), chunk):
            med[i:i + chunk] = torch.cdist(xc[i:i + chunk], xc).median(dim=1).values
        out.append(xc[med.argmin()])
    return torch.stack(out)
