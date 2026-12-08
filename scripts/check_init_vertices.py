"""How many of the 10 simplex vertices does a freshly initialised p_out map to distinct classes?

Supports DEVIATIONS.md D6 (backprop baseline dead-class pathology). For each seed we build the
MNIST one-hot Net exactly as train.py does (torch.manual_seed(seed), then Net(...)) and count the
distinct argmax classes of p_out(e_k), k = 0..9. CPU, < 10 s.

    PYTHONPATH=src python scripts/check_init_vertices.py
"""
import torch

from noprop.model import Net

counts = []
for seed in range(10):
    torch.manual_seed(seed)
    net = Net(1, 28, 10, 10)
    with torch.no_grad():
        counts.append(len(set(net.out(torch.eye(10)).argmax(1).tolist())))
print("distinct classes reached from the 10 vertices, seeds 0-9:", counts)
print(f"range {min(counts)}-{max(counts)}")
