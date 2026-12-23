#!/usr/bin/env python3
"""两状态 IPD 模型：活跃态 + 空闲态，带状态转移概率。"""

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


def fit_twostate(flows, class_name):
    class_flows = flows[class_name]
    all_log = np.concatenate([np.log1p(ipd) for _, ipd, _ in class_flows])
    threshold = float(np.quantile(all_log, 0.75))

    active_vals = []
    idle_vals = []
    trans = np.zeros((2, 2))
    for _, ipd, _ in class_flows:
        log_ipd = np.log1p(ipd)
        state = (log_ipd >= threshold).astype(int)
        active_vals.append(log_ipd[state == 0])
        idle_vals.append(log_ipd[state == 1])
        for t in range(1, len(state)):
            trans[state[t - 1], state[t]] += 1
    active = np.concatenate(active_vals)
    idle = np.concatenate(idle_vals)
    row = trans.sum(axis=1, keepdims=True)
    row[row == 0] = 1
    trans_prob = trans / row
    return {
        "threshold": threshold,
        "active_mean": float(active.mean()),
        "active_std": float(active.std()),
        "idle_mean": float(idle.mean()),
        "idle_std": float(idle.std()),
        "trans": trans_prob,
    }


def generate(class_flows, model, n, rng):
    rows = []
    for i in range(n):
        pattern = class_flows[rng.integers(len(class_flows))]
        size, _, direction = pattern
        state = 0
        log_ipd_seq = []
        for t in range(SEQ_LEN):
            if state == 0:
                val = rng.normal(model["active_mean"], model["active_std"])
            else:
                val = rng.normal(model["idle_mean"], model["idle_std"])
            log_ipd_seq.append(val)
            state = 0 if rng.random() < model["trans"][state, 0] else 1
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
    parser.add_argument("--output-csv", default="datasets/ipd_twostate_generated.csv")
    parser.add_argument("--report", default="results/ipd_twostate_report.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    out_csv = Path(args.output_csv)
    if not out_csv.is_absolute():
        out_csv = ROOT / args.output_csv
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / args.report
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    flows = load_flows(csv_path)
    real_df = pd.read_csv(csv_path)
    generated = []
    report = {}
    for name in CLASS_NAMES:
        model = fit_twostate(flows, name)
        gen_df = generate(flows[name], model, args.n_per_class, rng)
        gen_df["class"] = name
        generated.append(gen_df)
        real_ipd = real_df[real_df["class"] == name]["ipd_ms"]
        gen_ipd = gen_df["ipd_ms"]
        mean_auc, std_auc = evaluate(real_df, gen_df, name, args.folds, args.seed)
        report[name] = {
            "auc": round(mean_auc, 4),
            "auc_std": round(std_auc, 4),
            "real_ipd_mean": round(float(real_ipd.mean()), 2),
            "gen_ipd_mean": round(float(gen_ipd.mean()), 2),
            "real_ipd_std": round(float(real_ipd.std()), 2),
            "gen_ipd_std": round(float(gen_ipd.std()), 2),
        }
        print(
            f"{name:10s}  AUC={mean_auc:.4f} ± {std_auc:.4f}  "
            f"ipd mean {real_ipd.mean():.2f}->{gen_ipd.mean():.2f}  "
            f"ipd std {real_ipd.std():.2f}->{gen_ipd.std():.2f}"
        )

    gen_all = pd.concat(generated, ignore_index=True)
    gen_all.to_csv(out_csv, index=False)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已生成 {len(gen_all)} 行 -> {out_csv}")
    print(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
