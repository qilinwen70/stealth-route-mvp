#!/usr/bin/env python3
"""生成项目可视化结果图。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["video", "web", "heartbeat"]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def plot_replay_jitter():
    report = json.loads((ROOT / "results" / "ipd_replay_report.json").read_text())
    sigmas = [float(k) for k in report]
    plt.figure(figsize=(6.4, 4.2))
    for name in CLASS_NAMES:
        aucs = [report[str(s)][name]["auc"] for s in sigmas]
        plt.plot(sigmas, aucs, marker="o", label=name)
    plt.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("log-domain jitter sigma")
    plt.ylabel("detector AUC")
    plt.title("Replay + jitter baseline")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "fig1_replay_jitter.png", dpi=150)
    plt.close()


def plot_ipd_z():
    methods = {
        "two-state": "results/recalibrate_ipd_twostate.json",
        "burst": "results/recalibrate_ipd_burst.json",
        "markov": "results/recalibrate_ipd_markov.json",
    }
    data = {}
    for label, path in methods.items():
        rep = json.loads((ROOT / path).read_text())
        data[label] = [rep[name]["z_ipd"] for name in CLASS_NAMES]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    plt.figure(figsize=(7.2, 4.4))
    for i, (label, vals) in enumerate(data.items()):
        plt.bar(x + i * width, vals, width, label=label)
    plt.axhline(2.0, color="red", linestyle="--", linewidth=1)
    plt.text(2.55, 2.1, "acceptable z<2", color="red", fontsize=9)
    plt.xticks(x + width, CLASS_NAMES)
    plt.ylabel("IPD Wasserstein z-score")
    plt.title("IPD matching across models (lower is better)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "fig2_ipd_z.png", dpi=150)
    plt.close()


def plot_ipd_hist():
    real = pd.read_csv(ROOT / "datasets" / "real_traffic.csv")
    gen = pd.read_csv(ROOT / "datasets" / "ipd_markov_generated.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name in zip(axes, CLASS_NAMES):
        r = np.log1p(real[real["class"] == name]["ipd_ms"])
        g = np.log1p(gen[gen["class"] == name]["ipd_ms"])
        bins = np.linspace(min(r.min(), g.min()), max(r.max(), g.max()), 60)
        ax.hist(r, bins=bins, alpha=0.55, label="real", density=True)
        ax.hist(g, bins=bins, alpha=0.55, label="markov", density=True)
        ax.set_title(name)
        ax.set_xlabel("log1p(IPD)")
        ax.set_ylabel("density")
        ax.legend()
    fig.suptitle("IPD distribution: real vs nonparametric Markov model")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_ipd_hist.png", dpi=150)
    plt.close(fig)


def main():
    plot_replay_jitter()
    plot_ipd_z()
    plot_ipd_hist()
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
