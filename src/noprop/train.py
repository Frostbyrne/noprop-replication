"""Resumable training of NoProp-DT and the matched backprop baseline.

One epoch of NoProp-DT = for t in 1..T: one full pass over the shuffled
training set updating block t (own AdamW), the output layer and W_embed
(shared AdamW) with the Algorithm-1 loss L_t. One epoch of backprop = one pass
updating everything end-to-end with cross-entropy.

The run can stop at any batch boundary (wall-clock budget) and write a
checkpoint (model, all optimisers, torch RNG, data-order generator + current
permutation, epoch / phase / batch counters, running accumulators, metrics).
Resuming from it continues the identical trajectory (tested bit-exact in
tests/test_resume.py). Exit code 75 = checkpointed, more work left; 0 = done.
"""
import argparse
import csv
import datetime as dt
import json
import os
import platform
import sys
import time

import torch
import torch.nn.functional as F

from . import data as D
from .model import Net, noprop_block_loss
from .schedule import cosine_schedule

CONFIG_KEYS = ["dataset", "method", "seed", "T", "eta", "lr", "wd", "batch", "embed", "embed_dim",
               "clip_max", "bp_alpha_init", "n_train_subset", "full_eval_every", "eval_runs", "out_init"]
# keys added after the first checkpoints were written: value implied when absent from an old checkpoint
LEGACY_DEFAULTS = {"out_init": "default"}


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--method", choices=["noprop", "backprop"], default="noprop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100, help="target epoch count (may be raised on resume)")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--embed", choices=["onehot", "dim", "prototype"], default="onehot")
    p.add_argument("--embed_dim", type=int, default=20)
    p.add_argument("--clip_max", type=float, default=0.999)
    p.add_argument("--bp_alpha_init", type=float, default=0.5)
    p.add_argument("--out_init", choices=["default", "embed"], default="default",
                   help="init of p_out = Linear(d, m): PyTorch default, or weight = W_embed (identity for one-hot), bias 0")
    p.add_argument("--n_train_subset", type=int, default=0, help="smoke tests only: use first n training images")
    p.add_argument("--full_eval_every", type=int, default=5)
    p.add_argument("--eval_runs", type=int, default=5)
    p.add_argument("--out", default="out")
    p.add_argument("--data_root", default="data")
    p.add_argument("--budget", type=float, default=float("inf"), help="wall seconds before checkpoint+exit 75")
    p.add_argument("--max_batches", type=int, default=0, help="testing: checkpoint after this many batches in this process")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--eval_bs", type=int, default=1000)
    return p.parse_args(argv)


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


@torch.no_grad()
def evaluate(net, sched, method, x, y, seeds, bs, per_class=False):
    """Accuracy for each inference seed (stochastic z_0 and, for NoProp, eps_t).
    per_class=True additionally returns per-class accuracy of the first seed."""
    was = net.training
    net.eval()
    accs, pc = [], None
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        correct = 0
        preds = []
        for i in range(0, len(y), bs):
            xb = x[i:i + bs]
            logits = net.noprop_infer(xb, sched, g) if method == "noprop" else net.bp_forward(xb, g)
            preds.append(logits.argmax(1))
            correct += (preds[-1] == y[i:i + bs]).sum().item()
        accs.append(100.0 * correct / len(y))
        if per_class and pc is None:
            pr = torch.cat(preds)
            pc = [100.0 * (pr[y == c] == c).float().mean().item() for c in range(int(y.max()) + 1)]
    net.train(was)
    return (accs, pc) if per_class else accs


def main(argv=None):
    a = parse(argv)
    t_start = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    ck = torch.load(ckpt_path, weights_only=False) if os.path.exists(ckpt_path) else None
    if ck is not None:
        old = {**LEGACY_DEFAULTS, **ck["config"]}
        diff = {k: (old.get(k), cfg[k]) for k in CONFIG_KEYS if old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"config mismatch with checkpoint: {diff}")

    (xtr, ytr), (xte, yte), dinfo = D.load(a.dataset, a.data_root)
    if a.n_train_subset:
        xtr, ytr = xtr[:a.n_train_subset], ytr[:a.n_train_subset]
    in_ch, hw, m = D.INFO[a.dataset]

    torch.manual_seed(a.seed)
    protos = D.prototypes(xtr, ytr, m) if a.embed == "prototype" else None
    net = Net(in_ch, hw, m, a.T, a.embed, a.embed_dim, protos, a.bp_alpha_init)
    if a.out_init == "embed":
        with torch.no_grad():
            net.out.weight.copy_(net.W_embed)
            net.out.bias.zero_()
    sched = cosine_schedule(a.T, clip_max=a.clip_max)
    if a.method == "noprop":
        opts = [torch.optim.AdamW(net.block_params(t), lr=a.lr, weight_decay=a.wd) for t in range(1, a.T + 1)]
        opts.append(torch.optim.AdamW(net.shared_params(), lr=a.lr, weight_decay=a.wd))
        P = a.T
    else:
        opts = [torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)]
        P = 1
    data_gen = torch.Generator().manual_seed(10_000 + a.seed)
    N = len(ytr)
    nb = (N + a.batch - 1) // a.batch
    eval_seeds = [1000 * (a.seed + 1) + r for r in range(a.eval_runs)]

    def new_acc():
        return {"n": 0, "loss": 0.0, "ce": 0.0, "kl": 0.0, "correct": 0, "seen": 0,
                "mse": [0.0] * a.T, "wmse": [0.0] * a.T, "nmse": [0] * a.T, "train_secs": 0.0}

    st = {"epoch": 0, "phase": 0, "batch": 0, "perm": None, "acc": new_acc(), "metrics": [],
          "eval_secs_quick": None, "eval_secs_full": None, "shards": []}
    if ck is not None:
        net.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        st = ck["state"]
        data_gen.set_state(ck["data_gen"])
        torch.set_rng_state(ck["torch_rng"])
        print(f"RESUMED epoch={st['epoch']} phase={st['phase']} batch={st['batch']}", flush=True)
    else:
        print(f"FRESH {cfg}", flush=True)
    st["shards"].append({"start_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                         "github_run_id": os.environ.get("GITHUB_RUN_ID"), "cpu": cpu_model(),
                         "nproc": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                         "torch": torch.__version__, "python": platform.python_version(),
                         "from": [st["epoch"], st["phase"], st["batch"]], "data_sha256": dinfo["sha256_raw"]})
    batches_this_proc = 0
    proc_train_secs = 0.0

    def write_outputs(done):
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump({**cfg, "epochs_target": a.epochs, "schedule_alpha_bar": sched.alpha_bar.tolist(),
                       "schedule_snr_diff": [sched.snr_diff(t) for t in range(1, a.T + 1)],
                       "n_params_total": sum(p.numel() for p in net.parameters()),
                       "n_params_block": sum(p.numel() for p in net.blocks[0].parameters()),
                       "data": dinfo, "eval_seeds": eval_seeds}, f, indent=1)
        with open(os.path.join(a.out, "runinfo.json"), "w") as f:
            json.dump({"shards": st["shards"],
                       "total_shard_seconds": sum(s.get("seconds", 0) for s in st["shards"])}, f, indent=1)
        if st["metrics"]:
            keys = []
            for r in st["metrics"]:
                keys += [k for k in r if k not in keys]
            with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(st["metrics"])
        with open(os.path.join(a.out, "status.json"), "w") as f:
            json.dump({"epochs_done": st["epoch"], "epochs_target": a.epochs, "done": done,
                       "phase": st["phase"], "batch": st["batch"], "batches_per_phase": nb, "phases": P,
                       "shard_batches": batches_this_proc, "shard_train_secs": round(proc_train_secs, 1),
                       "shard_block_steps_per_sec": round(batches_this_proc * (1 if a.method == "noprop" else a.T)
                                                          / max(proc_train_secs, 1e-9), 3)}, f)

    def save_and_exit(done):
        sh = st["shards"][-1]
        sh["end_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        sh["seconds"] = round(time.time() - t_start, 1)
        sh["to"] = [st["epoch"], st["phase"], st["batch"]]
        tmp = ckpt_path + ".tmp"
        torch.save({"config": cfg, "model": net.state_dict(), "opts": [o.state_dict() for o in opts],
                    "state": st, "data_gen": data_gen.get_state(), "torch_rng": torch.get_rng_state()}, tmp)
        os.replace(tmp, ckpt_path)
        write_outputs(done)
        print(("DONE" if done else "CHECKPOINTED") + f" at epoch={st['epoch']} phase={st['phase']} batch={st['batch']}",
              flush=True)
        sys.exit(0 if done else 75)

    def over_budget(extra=0.0):
        if a.max_batches and batches_this_proc >= a.max_batches:
            return True
        return time.time() - t_start + extra > a.budget

    net.train()
    while st["epoch"] < a.epochs:
        # ---------------- training phases ----------------
        while st["phase"] < P:
            t = st["phase"] + 1
            if st["perm"] is None:
                st["perm"] = torch.randperm(N, generator=data_gen)
            perm, acc = st["perm"], st["acc"]
            while st["batch"] < nb:
                if over_budget():
                    save_and_exit(False)
                t0 = time.time()
                idx = perm[st["batch"] * a.batch:(st["batch"] + 1) * a.batch]
                x, y = xtr[idx], ytr[idx]
                for o in opts:
                    o.zero_grad(set_to_none=True)
                if a.method == "noprop":
                    loss, parts = noprop_block_loss(net, sched, t, x, y, a.eta)
                    loss.backward()
                    opts[t - 1].step()
                    opts[-1].step()
                    acc["ce"] += parts["ce"].item() * len(y)
                    acc["kl"] += parts["kl"].item() * len(y)
                    acc["mse"][t - 1] += parts["mse"].item() * len(y)
                    acc["wmse"][t - 1] += parts["weighted_mse"].item() * len(y)
                    acc["nmse"][t - 1] += len(y)
                else:
                    logits = net.bp_forward(x)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    opts[0].step()
                    acc["ce"] += loss.item() * len(y)
                    acc["correct"] += (logits.argmax(1) == y).sum().item()
                if not torch.isfinite(loss):
                    print(f"NON-FINITE loss at epoch {st['epoch']} phase {t} batch {st['batch']}", flush=True)
                acc["loss"] += loss.item() * len(y)
                acc["seen"] += len(y)
                st["batch"] += 1
                batches_this_proc += 1
                dtb = time.time() - t0
                acc["train_secs"] += dtb
                proc_train_secs += dtb
                if batches_this_proc % 200 == 0:
                    print(f"  epoch {st['epoch'] + 1} phase {t}/{P} batch {st['batch']}/{nb} "
                          f"{batches_this_proc / proc_train_secs:.2f} batch/s elapsed {time.time() - t_start:.0f}s", flush=True)
            st["phase"] += 1
            st["batch"] = 0
            st["perm"] = None
        # ---------------- end-of-epoch evaluation (phase P) ----------------
        ep = st["epoch"] + 1
        full = (ep % a.full_eval_every == 0) or ep == a.epochs
        q = st["eval_secs_quick"] or 120.0
        est = (st["eval_secs_full"] or q * (a.eval_runs + len(ytr) / len(yte))) if full else q
        if over_budget(extra=est):
            save_and_exit(False)
        t0 = time.time()
        acc = st["acc"]
        row = {"epoch": ep, "train_secs": round(acc["train_secs"], 1),
               "steps_per_sec": round(acc["seen"] / a.batch / max(acc["train_secs"], 1e-9), 3),
               "train_loss": acc["loss"] / max(acc["seen"], 1), "train_ce": acc["ce"] / max(acc["seen"], 1)}
        if a.method == "noprop":
            row["train_kl"] = acc["kl"] / max(acc["seen"], 1)
            for k in range(a.T):
                row[f"mse_t{k + 1}"] = acc["mse"][k] / max(acc["nmse"][k], 1)
            for k in range(a.T):
                row[f"wmse_t{k + 1}"] = acc["wmse"][k] / max(acc["nmse"][k], 1)
        else:
            row["train_acc_running"] = 100.0 * acc["correct"] / max(acc["seen"], 1)
            row["bp_alpha"] = " ".join(f"{v:.4f}" for v in torch.tanh(net.w.detach()).tolist())
        row["embed_norm"] = net.W_embed.detach().norm().item()
        seeds = eval_seeds if full else eval_seeds[:1]
        te, pc = evaluate(net, sched, a.method, xte, yte, seeds, a.eval_bs, per_class=True)
        row["test_acc"] = te[0]
        if len(pc) <= 10:
            row["test_acc_per_class"] = " ".join(f"{v:.1f}" for v in pc)
        else:
            row["test_classes_below_10pct"] = sum(v < 10 for v in pc)
        if full:
            row["test_acc_runs"] = " ".join(f"{v:.2f}" for v in te)
            row["test_acc_mean5"] = sum(te) / len(te)
            row["train_acc"] = evaluate(net, sched, a.method, xtr, ytr, eval_seeds[:1], a.eval_bs)[0]
        secs = time.time() - t0
        row["eval_secs"] = round(secs, 1)
        if full:
            st["eval_secs_full"] = secs
        else:
            st["eval_secs_quick"] = secs
        st["metrics"].append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if not k.startswith(("mse_t", "wmse_t"))}), flush=True)
        st["epoch"] = ep
        st["phase"] = 0
        st["acc"] = new_acc()
    save_and_exit(True)


if __name__ == "__main__":
    main()
