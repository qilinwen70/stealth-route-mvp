#!/usr/bin/env python3
"""公平基线：同类真实流量随机分成两半，训练随机森林区分两半。

理想情况下两半来自同一分布，AUC 应接近 0.5。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train_cgan import CLASS_NAMES, SEQ_LEN, sequence_features  # noqa: E402


def features_for_class(df: pd.DataFrame, class_name: str) -> np.ndarray:
    sub = df[df["class"] == class_name]
    windows = []
    for _, group in sub.groupby("sequence_id"):
        rows = group.sort_values("seq")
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
    parser.add_argument("--csv", default="datasets/real_traffic.csv")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/fair_baseline.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    report = {}
    for name in CLASS_NAMES:
        feats = features_for_class(df, name)[:, :5]
        if feats.shape[0] < 20:
            report[name] = {"note": "样本不足"}
            print(f"{name:10s}  样本不足")
            continue
        aucs = []
        for rep in range(args.repeats):
            y = np.where(np.random.RandomState(args.seed + rep).rand(feats.shape[0]) < 0.5, 0, 1)
            x_tr, x_te, y_tr, y_te = train_test_split(
                feats, y, test_size=0.3, random_state=args.seed + rep, stratify=y
            )
            clf = RandomForestClassifier(
                n_estimators=100, max_depth=3, random_state=args.seed, n_jobs=-1
            )
            clf.fit(x_tr, y_tr)
            proba = clf.predict_proba(x_te)[:, 1]
            aucs.append(float(roc_auc_score(y_te, proba)))
        report[name] = {
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
        }
        print(
            f"{name:10s}  公平基线 AUC = {report[name]['mean_auc']:.4f} ± "
            f"{report[name]['std_auc']:.4f}"
        )

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {output}")


if __name__ == "__main__":
    main()
