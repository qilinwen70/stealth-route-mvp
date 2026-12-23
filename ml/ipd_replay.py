#!/usr/bin/env python3
"""真实 IPD 重放 + 对数域抖动基线。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["video", "web", "heartbeat"]
SEQ_LEN = 50


def ipd_features(ipd_ms: np.ndarray) -> np.ndarray:
    log_ipd = np.log1p(ipd_ms)
    q = np.quantile(log_ipd, [0.1, 0.25, 0.5, 0.75, 0.9])
    return np.concatenate([[log_ipd.mean(), log_ipd.std()], q])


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


def generate(flows, class_name, n, sigma, rng):
    class_flows = flows[class_name]
    rows = []
    for i in range(n):
        size, ipd, direction = class_flows[rng.integers(len(class_flows))]
        jittered = np.expm1(np.log1p(ipd) + rng.normal(0.0, sigma, ipd.shape))
        for t in range(SEQ_LEN):
            rows.append(
                {
                    "class": class_name,
                    "flow_id": i,
                    "sequence_id": i,
                    "seq": t,
                    "size": int(round(size[t])),
                    "ipd_ms": round(float(jittered[t]), 6),
                    "dir": int(direction[t]),
                }
            )
    return pd.DataFrame(rows)


def evaluate(real_df, gen_df, class_name, folds, seed):
    def feats(df):
        out = []
        for _, group in df[df["class"] == class_name].groupby("sequence_id"):
            group = group.sort_values("seq")
            if len(group) < SEQ_LEN:
                continue
            out.append(ipd_features(group["ipd_ms"].to_numpy(dtype=np.float64)))
        return np.asarray(out)

    real = feats(real_df)
    gen = feats(gen_df)
    n = min(real.shape[0], gen.shape[0])
    x = np.vstack([real[:n], gen[:n]])
    y = np.hstack([np.zeros(n), np.ones(n)]).astype(np.int64)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(x, y):
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=3, random_state=seed, n_jobs=-1
        )
        clf.fit(x[tr], y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1])))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/real_traffic.csv")
    parser.add_argument("--n-per-class", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument(
        "--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
    )
    parser.add_argument("--report", default="results/ipd_replay_report.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)

    flows = load_flows(csv_path)
    real_df = pd.read_csv(csv_path)
    report = {}
    for sigma in args.sigmas:
        rng = np.random.default_rng(args.seed)
        parts = []
        for name in CLASS_NAMES:
            parts.append(generate(flows, name, args.n_per_class, sigma, rng))
        gen_df = pd.concat(parts, ignore_index=True)
        row = {}
        for name in CLASS_NAMES:
            auc, std = evaluate(real_df, gen_df, name, args.folds, args.seed)
            row[name] = {"auc": round(auc, 4), "std": round(std, 4)}
        report[str(sigma)] = row
        print(f"sigma={sigma:.2f}  " + "  ".join(f"{k}={v['auc']:.4f}" for k, v in row.items()))

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
