"""Figures and key numbers for the NoProp replication report.

Reads results/<dataset>/<method>/seed<k>/metrics.csv directly (no training code
needed) and writes docs/fig/*.png and analysis/key_numbers.json.

    python analysis/make_figures.py

Only matplotlib and numpy are required.
"""
import csv
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "fig"
FIG.mkdir(parents=True, exist_ok=True)

# Paper, Table 1 (identical in arXiv v1 and v2), one-hot, NoProp-DT vs backprop.
PAPER = {
    "mnist": {"epochs": 100,
              "noprop": {"test": 99.47, "test_se": 0.05, "train": 99.92},
              "backprop": {"test": 99.46, "test_se": 0.06, "train": 100.0}},
    "cifar10": {"epochs": 150,
                "noprop": {"test": 79.25, "train": 95.0},
                "backprop": {"test": 79.92, "train": 99.98}},
    "cifar100": {"epochs": 150,
                 "noprop": {"test": 45.93, "train": 85.0},
                 "backprop": {"test": 45.85, "train": 98.6}},
}

C_NP, C_BP, C_GREY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, RULE = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10.5, "legend.frameon": False, "savefig.dpi": 160,
})

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def fnum(x):
    return float(x) if x not in ("", None) else None


def load(dataset, method, seed):
    p = RES / dataset / method / f"seed{seed}" / "metrics.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    out = {"epoch": [], "test1": [], "test5": [], "train": [], "runs": []}
    for r in rows:
        out["epoch"].append(int(r["epoch"]))
        out["test1"].append(fnum(r.get("test_acc")))
        out["test5"].append(fnum(r.get("test_acc_mean5")))
        out["train"].append(fnum(r.get("train_acc")))
        runs = r.get("test_acc_runs") or ""
        out["runs"].append([float(v) for v in runs.split()] if runs else None)
    info = RES / dataset / method / f"seed{seed}" / "runinfo.json"
    out["runner_hours"] = (json.load(open(info)).get("total_shard_seconds", 0) / 3600
                           if info.exists() else None)
    return out


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else None)


def r2(x):
    return None if x is None else round(x, 3)


def plot_dataset(dataset, runs, paper):
    """Test accuracy curves (all seeds) + train accuracy at full-eval epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = {"noprop": "NoProp-DT", "backprop": "Backprop (p_out init = W_embed)"}
    colors = {"noprop": C_NP, "backprop": C_BP}
    for key, ax, title in (("test", axes[0], "Test accuracy"),
                           ("train", axes[1], "Train accuracy (full-eval epochs)")):
        for m in ("noprop", "backprop"):
            for s, d in sorted(runs[m].items()):
                ep = np.array(d["epoch"])
                if key == "test":
                    ax.plot(ep, d["test1"], color=colors[m], lw=1.2, alpha=0.45)
                    idx = [i for i, v in enumerate(d["test5"]) if v is not None]
                    ax.plot(ep[idx], [d["test5"][i] for i in idx], "o",
                            color=colors[m], ms=5, mec="#fcfcfb", mew=1.2,
                            label=labels[m] if s == 0 else None)
                else:
                    idx = [i for i, v in enumerate(d["train"]) if v is not None]
                    ax.plot(ep[idx], [d["train"][i] for i in idx], "-o",
                            color=colors[m], lw=1.6, ms=5, mec="#fcfcfb", mew=1.2,
                            label=labels[m] if s == 0 else None)
            ref = paper[m][key]
            other = paper["backprop" if m == "noprop" else "noprop"][key]
            above = ref >= other
            ax.axhline(ref, color=colors[m], ls="--", lw=1.2)
            ax.annotate(f"paper {m if m == 'backprop' else 'NoProp-DT'}, {paper['epochs']} ep: {ref:.2f}",
                        xy=(1.0, ref), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3 if above else -11),
                        textcoords="offset points", ha="right", fontsize=8.5,
                        color=INK2)
        ax.set_xlabel(f"epoch (paper trains {paper['epochs']})")
        ax.set_ylabel("accuracy (%)")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].set_ylim(97.4, 99.75)
    axes[1].set_ylim(98.4, 100.25)
    axes[0].legend(loc="lower right", fontsize=9, bbox_to_anchor=(1.0, 0.12))
    fig.text(0.01, 0.005, "Lines: 1 inference run per epoch (all 3 seeds). Dots: mean of 5 "
             "inference runs at full-eval epochs. Dashed: paper Table 1 (100 epochs).\n"
             "Backprop seed 2 epoch 1 (93.9) lies below the test-panel axis.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / f"{dataset}_accuracy.png")
    plt.close(fig)


def plot_defaultinit(base, default):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for s, d in sorted(base.items()):
        ax.plot(d["epoch"], d["test1"], "-o", color=C_BP, lw=1.6, ms=4,
                label="Backprop, p_out init = W_embed (used)" if s == 0 else None)
    for s, d in sorted(default.items()):
        ax.plot(d["epoch"], d["test1"], "-s", color=C_GREY, lw=1.6, ms=4,
                label="Backprop, PyTorch default init (excluded)" if s == 0 else None)
        ax.annotate(f"seed {s}", xy=(d["epoch"][-1], d["test1"][-1]),
                    xytext=(5, 0), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="center")
    ax.set_ylim(50, 100.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%), 1 inference run")
    ax.set_title("MNIST backprop baseline: output-layer initialisation", loc="left",
                 fontsize=11, color=INK)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "mnist_backprop_init.png")
    plt.close(fig)


def plot_paired(epochs, diffs):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.axhline(0, color=INK2, lw=1)
    for j, e in enumerate(epochs):
        d = diffs[e]
        ax.plot([e] * len(d), d, "o", color=C_NP, ms=6, alpha=0.6, mec="#fcfcfb")
        m = float(np.mean(d))
        sd = float(np.std(d, ddof=1))
        h = T975[len(d) - 1] * sd / math.sqrt(len(d))
        ax.errorbar([e + 0.6], [m], yerr=[[h], [h]], fmt="D", color=INK, ms=5,
                    capsize=3, lw=1.2, label="mean, 95% t-interval (n = 3)" if j == 0 else None)
    ax.plot([], [], "o", color=C_NP, label="per seed")
    ax.axhline(0.01, color=C_NP, ls="--", lw=1.1)
    ax.annotate("paper, 100 ep: +0.01", xy=(1.0, 0.01), xycoords=("axes fraction", "data"),
                xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=8.5,
                color=INK2)
    ax.set_xticks(epochs)
    ax.set_xlabel("epoch")
    ax.set_ylabel("NoProp-DT − backprop (points)")
    ax.set_title("MNIST paired test-accuracy difference (5-run mean per seed)",
                 loc="left", fontsize=11, color=INK)
    ax.set_ylim(-0.55, 0.45)
    ax.legend(loc="lower left", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "mnist_paired_diff.png")
    plt.close(fig)


def main():
    key = {"generated_by": "analysis/make_figures.py",
           "source": "results/<dataset>/<method>/seed<k>/metrics.csv",
           "accuracy_unit": "percent",
           "test_definition": "mean of 5 stochastic inference runs (eval seeds 1000+r) per seed; seed-level mean and SD (ddof=1) over seeds",
           "paper_table1_onehot": PAPER, "datasets": {}}
    for dataset in ("mnist", "cifar10", "cifar100"):
        runs = {m: {} for m in ("noprop", "backprop", "backprop-defaultinit")}
        for m in runs:
            for s in range(3):
                d = load(dataset, m, s)
                if d is not None:
                    runs[m][s] = d
        if not runs["noprop"] and not runs["backprop"]:
            key["datasets"][dataset] = {"status": "not run", "epochs_trained": 0}
            continue
        entry = {"paper_epochs": PAPER[dataset]["epochs"], "methods": {}}
        full_eval = sorted(set.intersection(*[
            {e for e, v in zip(d["epoch"], d["test5"]) if v is not None}
            for m in ("noprop", "backprop") for d in runs[m].values()]))
        entry["matched_full_eval_epochs"] = full_eval
        for m in ("noprop", "backprop"):
            me = {"n_seeds": len(runs[m]), "epochs_done": {s: max(d["epoch"]) for s, d in runs[m].items()},
                  "runner_hours": {s: r2(d["runner_hours"]) for s, d in runs[m].items()},
                  "by_epoch": {}}
            for e in full_eval:
                t5 = [d["test5"][d["epoch"].index(e)] for d in runs[m].values()]
                tr = [d["train"][d["epoch"].index(e)] for d in runs[m].values()]
                allruns = sum((d["runs"][d["epoch"].index(e)] or [] for d in runs[m].values()), [])
                mt, st = mean_sd(t5)
                mr, sr = mean_sd(tr)
                se15 = float(np.std(allruns, ddof=1) / math.sqrt(len(allruns))) if allruns else None
                me["by_epoch"][e] = {"test_per_seed": [r2(x) for x in t5],
                                     "test_mean": r2(mt), "test_sd": r2(st),
                                     "test_se_paper_style_15": r2(se15),
                                     "train_per_seed": [r2(x) for x in tr],
                                     "train_mean": r2(mr), "train_sd": r2(sr)}
            entry["methods"][m] = me
        diffs = {}
        paired = {}
        for e in full_eval:
            seeds = sorted(set(runs["noprop"]) & set(runs["backprop"]))
            d = [runs["noprop"][s]["test5"][runs["noprop"][s]["epoch"].index(e)]
                 - runs["backprop"][s]["test5"][runs["backprop"][s]["epoch"].index(e)] for s in seeds]
            diffs[e] = d
            m, sd = mean_sd(d)
            h = T975[len(d) - 1] * sd / math.sqrt(len(d))
            paired[e] = {"per_seed": [r2(x) for x in d], "mean": r2(m),
                         "ci95_t": [r2(m - h), r2(m + h)], "n": len(d)}
        entry["paired_noprop_minus_backprop"] = paired
        if runs["backprop-defaultinit"]:
            entry["backprop_defaultinit_excluded"] = {
                s: {"epochs_done": max(d["epoch"]),
                    "last_test_1run": d["test1"][-1]} for s, d in runs["backprop-defaultinit"].items()}
        key["datasets"][dataset] = entry
        plot_dataset(dataset, {m: runs[m] for m in ("noprop", "backprop")}, PAPER[dataset])
        if dataset == "mnist":
            plot_paired(full_eval, diffs)
            if runs["backprop-defaultinit"]:
                plot_defaultinit(runs["backprop"], runs["backprop-defaultinit"])
    with open(ROOT / "analysis" / "key_numbers.json", "w") as f:
        json.dump(key, f, indent=1)
    print(json.dumps({k: v.get("paired_noprop_minus_backprop", v) for k, v in key["datasets"].items()}, indent=1))


if __name__ == "__main__":
    main()
