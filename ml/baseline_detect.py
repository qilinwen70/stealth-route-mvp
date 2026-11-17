#!/usr/bin/env python3
"""真实 vs 真实基线：同类真实流量按“流”分成两组，训练随机森林区分它们。

如果 AUC 接近 0.5，说明检测流程公平、没有数据泄漏；
如果 AUC 明显高于 0.5，说明窗口划分或特征构造有问题。
"""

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


def windows_for_class(df: pd.DataFrame, class_name: str):
    sub = df[df["class"] == class_name]
    flows = sub.groupby("flow_id")["sequence_id"].unique()
    windows = []
    flow_labels = []
    for flow_id, seq_ids in flows.items():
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
            flow_labels.append(flow_id)
    if not windows:
        return None, None, None
    features = sequence_features(np.stack(windows))
    return features, np.asarray(flow_labels), flows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/local/traffic.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/baseline_report.json")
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
    for class_name in CLASS_NAMES:
        feats, flow_labels, flows = windows_for_class(df, class_name)
        if feats is None or len(np.unique(flow_labels)) < 2:
            report[class_name] = {"note": "样本或流数不足"}
            print(f"{class_name:10s}  流数不足，跳过")
            continue

        # 每个流按顺序交替打上 0/1 标签，用于“同类别内两组”的检测任务
        unique_flows = np.unique(flow_labels)
        flow_to_label = {f: i % 2 for i, f in enumerate(unique_flows)}
        y = np.asarray([flow_to_label[f] for f in flow_labels])

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        aucs = []
        for train_idx, test_idx in skf.split(feats, y):
            clf = RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=args.seed, n_jobs=-1
            )
            clf.fit(feats[train_idx], y[train_idx])
            proba = clf.predict_proba(feats[test_idx])[:, 1]
            aucs.append(float(roc_auc_score(y[test_idx], proba)))
        report[class_name] = {
            "flows": int(len(unique_flows)),
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
            "folds": [round(v, 4) for v in aucs],
        }
        print(
            f"{class_name:10s}  流数={len(unique_flows)}  "
            f"真实vs真实 AUC={report[class_name]['mean_auc']:.4f} ± "
            f"{report[class_name]['std_auc']:.4f}"
        )

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {output}")


if __name__ == "__main__":
    main()
