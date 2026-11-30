#!/usr/bin/env python3
"""非参数半马尔可夫 IPD 模型：持续时间与状态值都从真实经验分布重采样。"""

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
        flows[class_name].append(
            (
                group["size"].to_numpy(dtype=np.float64),
                group["ipd_ms"].to_numpy(dtype=np.float64),
                group["dir"].to_numpy(dtype=np.float64),
            )
        )
    return flows


def fit_pools(flows, class_name):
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
        diffs = np.diff(np.concatenate([[0], state, [0]]))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for s, e in zip(starts, ends):
            if s == 0 or e == len(state):
                continue
            if state[s] == 0:
                active_lens.append(e - s)
                active_vals.append(log_ipd[s:e])
            else:
                idle_lens.append(e - s)
                idle_vals.append(log_ipd[s:e])
    return {
        "active_vals": np.concatenate(active_vals) if active_vals else np.array([0.0]),
        "idle_vals": np.concatenate(idle_vals) if idle_vals else np.array([threshold]),
        "active_lens": np.asarray(active_lens) if active_lens else np.array([1]),
        "idle_lens": np.asarray(idle_lens) if idle_lens else np.array([1]),
    }


def generate(class_flows, pools, n, rng):
    rows = []
    for i in range(n):
        size, _, direction = class_flows[rng.integers(len(class_flows))]
        log_ipd_seq = []
        state = 0
        while len(log_ipd_seq) < SEQ_LEN:
            if state == 0:
                length = int(rng.choice(pools["active_lens"]))
                values = pools["active_vals"]
            else:
                length = int(rng.choice(pools["idle_lens"]))
                values = pools["idle_vals"]
            take = min(length, SEQ_LEN - len(log_ipd_seq))
            log_ipd_seq.extend(rng.choice(values, size=take))
            state = 1 - state
        ipd = np.expm1(np.asarray(log_ipd_seq[:SEQ_LEN]))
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
    parser.add_argument("--output", default="datasets/ipd_markov_generated.csv")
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
        pools = fit_pools(flows, name)
        gen_df = generate(flows[name], pools, args.n_per_class, rng)
        gen_df["class"] = name
        generated.append(gen_df)
    gen_all = pd.concat(generated, ignore_index=True)
    gen_all.to_csv(output, index=False)
    print(f"已生成 {len(gen_all)} 行 -> {output}")


if __name__ == "__main__":
    main()
