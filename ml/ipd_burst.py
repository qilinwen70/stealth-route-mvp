#!/usr/bin/env python3
"""活跃/空闲持续时间模型：活跃几何分布，空闲对数正态重尾。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["video", "web", "heartbeat"]
SEQ_LEN = 50


def load_flows(csv_path: Path):
    df = pd.read_csv(csv_path)
    flows = {name: [] for name in CLASS_NAMES}
    for (class_name, seq_id), group in df.groupby(["class", "sequence_id"]):
        if class_name not in flows or len(group) < SEQ_LEN:
            continue
        group = group.sort_values("seq").head(SEQ_LEN)
        size = group["size"].to_numpy(dtype=np.float64)
        ipd = group["ipd_ms"].to_numpy(dtype=np.float64)
        direction = group["dir"].to_numpy(dtype=np.float64)
        flows[class_name].append((size, ipd, direction))
    return flows


def fit_burst(flows, class_name):
    class_flows = flows[class_name]
    all_log = np.concatenate([np.log1p(ipd) for _, ipd, _ in class_flows])
    threshold = float(np.quantile(all_log, 0.75))

    active_vals = []
    idle_vals = []
    active_lens = []
    idle_lens = []
    for _, ipd, _ in class_flows:
        log_ipd = np.log1p(ipd)
        state = (log_ipd >= threshold).astype(int)
        # 提取 run，丢弃首尾不完整的 run
        diffs = np.diff(np.concatenate([[0], state, [0]]))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for s, e in zip(starts, ends):
            if s == 0 or e == len(state):
                continue
            length = e - s
            if state[s] == 0:
                active_lens.append(length)
                active_vals.append(log_ipd[s:e])
            else:
                idle_lens.append(length)
                idle_vals.append(log_ipd[s:e])

    active = np.concatenate(active_vals) if active_vals else np.array([0.0])
    idle = np.concatenate(idle_vals) if idle_vals else np.array([threshold])
    active_lens = np.asarray(active_lens) if active_lens else np.array([1])
    idle_lens = np.asarray(idle_lens) if idle_lens else np.array([1])
    idle_log_mean = float(np.log(idle_lens).mean())
    idle_log_std = float(np.log(idle_lens).std())
    active_p_end = 1.0 / max(1.0, float(active_lens.mean()))
    return {
        "threshold": threshold,
        "active_mean": float(active.mean()),
        "active_std": float(active.std()),
        "idle_mean": float(idle.mean()),
        "idle_std": float(idle.std()),
        "active_p_end": active_p_end,
        "idle_log_mean": idle_log_mean,
        "idle_log_std": idle_log_std,
    }


def geometric(p, rng):
    return int(rng.geometric(p))


def generate(class_flows, model, n, rng):
    rows = []
    for i in range(n):
        pattern = class_flows[rng.integers(len(class_flows))]
        size, _, direction = pattern
        log_ipd_seq = []
        state = 0
        while len(log_ipd_seq) < SEQ_LEN:
            if state == 0:
                length = geometric(model["active_p_end"], rng)
            else:
                length = max(1, int(round(np.exp(rng.normal(model["idle_log_mean"], model["idle_log_std"])))))
            for _ in range(length):
                if len(log_ipd_seq) >= SEQ_LEN:
                    break
                if state == 0:
                    log_ipd_seq.append(rng.normal(model["active_mean"], model["active_std"]))
                else:
                    log_ipd_seq.append(rng.normal(model["idle_mean"], model["idle_std"]))
            state = 1 - state
        ipd = np.expm1(np.asarray(log_ipd_seq))
        for t in range(SEQ_LEN):
            rows.append(
                {
                    "class": None,
                    "flow_id": i,
                    "sequence_id": i,
                    "seq": t,
                    "size": int(round(size[t])),
                    "ipd_ms": round(float(ipd[t]), 6),
                    "dir": int(direction[t]),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/real_traffic.csv")
    parser.add_argument("--n-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--output", default="datasets/ipd_burst_generated.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    flows = load_flows(csv_path)
    generated = []
    for name in CLASS_NAMES:
        model = fit_burst(flows, name)
        print(
            f"{name:10s}  active_mean={model['active_mean']:.3f}  "
            f"idle_mean={model['idle_mean']:.3f}  idle_log_std={model['idle_log_std']:.3f}"
        )
        gen_df = generate(flows[name], model, args.n_per_class, rng)
        gen_df["class"] = name
        generated.append(gen_df)
    gen_all = pd.concat(generated, ignore_index=True)
    gen_all.to_csv(output, index=False)
    print(f"\n已生成 {len(gen_all)} 行 -> {output}")


if __name__ == "__main__":
    main()
