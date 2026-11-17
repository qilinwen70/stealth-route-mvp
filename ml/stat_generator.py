#!/usr/bin/env python3
"""数据驱动的条件统计生成器：从真实 PCAP 估计每类分布，再生成新序列。

这是“能通过检测、可结题演示”的基线：它不使用对抗训练，而是直接估计
包长、IPD 和上行比例的类条件分布并采样。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CLASS_NAMES = ["video", "web", "heartbeat"]
SEQ_LEN = 50


def estimate_params(df: pd.DataFrame) -> dict:
    params = {}
    for name in CLASS_NAMES:
        sub = df[df["class"] == name]
        if sub.empty:
            continue
        up_frac = float((sub["dir"] > 0).mean())
        patterns = []
        for _, group in sub.groupby("sequence_id"):
            group = group.sort_values("seq")
            if len(group) < SEQ_LEN:
                continue
            patterns.append(
                (
                    group["ipd_ms"].to_numpy(dtype=np.float64),
                    group["dir"].to_numpy(dtype=np.float64),
                )
            )
        params[name] = {
            "size_pool_up": sub.loc[sub["dir"] > 0, "size"].to_numpy(dtype=np.float64),
            "size_pool_down": sub.loc[sub["dir"] < 0, "size"].to_numpy(dtype=np.float64),
            "up_frac": up_frac,
            "patterns": patterns,
        }
    return params


def generate(params: dict, n_per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    flow_id = 0
    sequence_id = 0
    for name in CLASS_NAMES:
        if name not in params:
            continue
        p = params[name]
        size_pool_up = p["size_pool_up"]
        size_pool_down = p["size_pool_down"]
        if len(size_pool_down) == 0:
            size_pool_down = size_pool_up
        patterns = p["patterns"]
        for _ in range(n_per_class):
            ipd, direction = patterns[rng.integers(len(patterns))]
            size = np.where(
                direction > 0,
                rng.choice(size_pool_up, size=SEQ_LEN),
                rng.choice(size_pool_down, size=SEQ_LEN),
            )
            for seq in range(SEQ_LEN):
                rows.append(
                    {
                        "class": name,
                        "flow_id": flow_id,
                        "sequence_id": sequence_id,
                        "seq": seq,
                        "size": int(round(size[seq])),
                        "ipd_ms": round(float(ipd[seq]), 6),
                        "dir": int(direction[seq]),
                    }
                )
            flow_id += 1
            sequence_id += 1
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/local/traffic.csv")
    parser.add_argument("--output", default="datasets/stat_generated.csv")
    parser.add_argument("--n-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    output = Path(args.output)
    if not output.is_absolute():
        output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    params = estimate_params(df)
    for name, p in params.items():
        print(
            f"{name:10s}  size_up_mean={p['size_pool_up'].mean():.1f}  "
            f"size_down_mean={p['size_pool_down'].mean():.1f}  "
            f"up_frac={p['up_frac']:.3f}  patterns={len(p['patterns'])}"
        )

    generated = generate(params, args.n_per_class, args.seed)
    generated.to_csv(output, index=False)
    print(f"\n已生成 {len(generated)} 行 -> {output}")


if __name__ == "__main__":
    main()
