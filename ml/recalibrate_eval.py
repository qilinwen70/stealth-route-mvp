#!/usr/bin/env python3
"""重新校准的评估：以真实数据内部波动为容忍度，用 Wasserstein 距离判定。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["video", "web", "heartbeat"]
SEQ_LEN = 50


def wasserstein1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    pts = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(a, pts, side="right") / len(a)
    cb = np.searchsorted(b, pts, side="right") / len(b)
    diffs = np.diff(pts, prepend=pts[0])
    return float(np.sum(np.abs(ca - cb) * diffs))


def collect(df: pd.DataFrame, class_name: str):
    sizes = []
    log_ipds = []
    for _, group in df[df["class"] == class_name].groupby("sequence_id"):
        group = group.sort_values("seq")
        if len(group) < SEQ_LEN:
            continue
        sizes.append(group["size"].to_numpy(dtype=np.float64))
        log_ipds.append(np.log1p(group["ipd_ms"].to_numpy(dtype=np.float64)))
    return sizes, log_ipds


def reference_distances(sizes, log_ipds, repeats=20, seed=7):
    rng = np.random.default_rng(seed)
    size_d = []
    ipd_d = []
    n = len(sizes)
    for _ in range(repeats):
        idx = rng.permutation(n)
        half = n // 2
        s1 = np.concatenate([sizes[i] for i in idx[:half]])
        s2 = np.concatenate([sizes[i] for i in idx[half : 2 * half]])
        i1 = np.concatenate([log_ipds[i] for i in idx[:half]])
        i2 = np.concatenate([log_ipds[i] for i in idx[half : 2 * half]])
        size_d.append(wasserstein1d(s1, s2))
        ipd_d.append(wasserstein1d(i1, i2))
    return np.asarray(size_d), np.asarray(ipd_d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="datasets/real_traffic.csv")
    parser.add_argument("--generated", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report", default="results/recalibrate_report.json")
    args = parser.parse_args()

    real_path = Path(args.real)
    gen_path = Path(args.generated)
    report_path = Path(args.report)
    if not real_path.is_absolute():
        real_path = ROOT / real_path
    if not gen_path.is_absolute():
        gen_path = ROOT / gen_path
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)

    real_df = pd.read_csv(real_path)
    gen_df = pd.read_csv(gen_path)
    report = {}
    for name in CLASS_NAMES:
        real_sizes, real_ipds = collect(real_df, name)
        gen_sizes, gen_ipds = collect(gen_df, name)
        if not real_sizes or not gen_sizes:
            report[name] = {"note": "样本不足"}
            print(f"{name:10s}  样本不足")
            continue
        ref_size, ref_ipd = reference_distances(
            real_sizes, real_ipds, args.repeats, args.seed
        )
        real_all_size = np.concatenate(real_sizes)
        real_all_ipd = np.concatenate(real_ipds)
        gen_all_size = np.concatenate(gen_sizes)
        gen_all_ipd = np.concatenate(gen_ipds)
        d_size = wasserstein1d(real_all_size, gen_all_size)
        d_ipd = wasserstein1d(real_all_ipd, gen_all_ipd)
        z_size = (d_size - ref_size.mean()) / (ref_size.std() + 1e-12)
        z_ipd = (d_ipd - ref_ipd.mean()) / (ref_ipd.std() + 1e-12)
        report[name] = {
            "w_size": round(d_size, 4),
            "w_ipd": round(d_ipd, 4),
            "ref_size_mean": round(float(ref_size.mean()), 4),
            "ref_size_std": round(float(ref_size.std()), 4),
            "ref_ipd_mean": round(float(ref_ipd.mean()), 4),
            "ref_ipd_std": round(float(ref_ipd.std()), 4),
            "z_size": round(float(z_size), 2),
            "z_ipd": round(float(z_ipd), 2),
        }
        verdict = "可接受" if max(abs(z_size), abs(z_ipd)) < 2 else "超差"
        print(
            f"{name:10s}  W_size={d_size:.4f}(z={z_size:.2f})  "
            f"W_ipd={d_ipd:.4f}(z={z_ipd:.2f})  -> {verdict}"
        )

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
