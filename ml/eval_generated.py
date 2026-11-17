#!/usr/bin/env python3
"""评估统计生成器：真实流量 vs 生成流量的检测 AUC。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train_cgan import CLASS_NAMES, SEQ_LEN, sequence_features  # noqa: E402


def features(df: pd.DataFrame, class_name: str, one_per_flow: bool) -> np.ndarray:
    sub = df[df["class"] == class_name]
    if one_per_flow:
        # 每个流只取第一个窗口，避免窗口重叠造成泄漏
        seq_ids = sub.groupby("flow_id")["sequence_id"].min().to_numpy()
    else:
        seq_ids = sub["sequence_id"].unique()
    windows = []
    for seq_id in seq_ids:
        rows = sub[sub["sequence_id"] == seq_id].sort_values("seq")
        if len(rows) < SEQ_LEN:
            continue
        raw = np.stack(
            [
                rows["size"].to_numpy(dtype=np.float64),
                rows["ipd_ms"].to_numpy(dtype=np.float64),
                rows["dir"].to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        windows.append(raw)
    if not windows:
        return np.zeros((0, 0))
    return sequence_features(np.stack(windows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="datasets/local/traffic.csv")
    parser.add_argument("--generated", default="datasets/stat_generated.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/stat_report.json")
    args = parser.parse_args()

    real_path = Path(args.real)
    gen_path = Path(args.generated)
    output = Path(args.output)
    if not real_path.is_absolute():
        real_path = ROOT / real_path
    if not gen_path.is_absolute():
        gen_path = ROOT / gen_path
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    real_df = pd.read_csv(real_path)
    gen_df = pd.read_csv(gen_path)
    report = {}
    for name in CLASS_NAMES:
        real_feats = features(real_df, name, one_per_flow=False)
        gen_feats = features(gen_df, name, one_per_flow=False)
        if real_feats.shape[0] == 0 or gen_feats.shape[0] == 0:
            report[name] = {"note": "样本不足"}
            print(f"{name:10s}  样本不足")
            continue
        # 使用 5 个统计特征，避免直方图特征在小样本上过拟合
        real_feats = real_feats[:, :5]
        gen_feats = gen_feats[:, :5]
        n = min(real_feats.shape[0], gen_feats.shape[0])
        x = np.vstack([real_feats[:n], gen_feats[:n]]).astype(np.float64)
        y = np.hstack([np.zeros(n), np.ones(n)]).astype(np.int64)

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        aucs = []
        for train_idx, test_idx in skf.split(x, y):
            clf = RandomForestClassifier(
                n_estimators=100, max_depth=3, random_state=args.seed, n_jobs=-1
            )
            clf.fit(x[train_idx], y[train_idx])
            proba = clf.predict_proba(x[test_idx])[:, 1]
            aucs.append(float(roc_auc_score(y[test_idx], proba)))
        report[name] = {
            "real_windows": int(real_feats.shape[0]),
            "gen_windows": int(gen_feats.shape[0]),
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
        }
        print(
            f"{name:10s}  真实 vs 生成 AUC = {report[name]['mean_auc']:.4f} ± "
            f"{report[name]['std_auc']:.4f}"
        )

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {output}")


if __name__ == "__main__":
    main()
