#!/usr/bin/env python3
"""用 1D-CNN 作为攻击检测器，对真实流量和 GAN 生成流量做五折交叉验证。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train_cgan import (  # noqa: E402
    CLASS_NAMES,
    COND_DIM,
    FEAT_DIM,
    SEQ_LEN,
    TEMPLATES,
    Z_DIM,
    Generator,
    load_csv_data,
    norm_to_ipd,
    norm_to_size,
)


class CnnDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(FEAT_DIM, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.main(x)


def to_feats(normalized_flat: np.ndarray) -> np.ndarray:
    return normalized_flat.reshape(-1, SEQ_LEN, FEAT_DIM).transpose(0, 2, 1)


def train_fold(model, x_train, y_train):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    x_t = torch.from_numpy(x_train)
    y_t = torch.from_numpy(y_train).float()
    dataset = torch.utils.data.TensorDataset(x_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    for _ in range(20):
        for xb, yb in loader:
            opt.zero_grad()
            out = model(xb).squeeze(1)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()


def predict(model, x):
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x)).squeeze(1).numpy()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/local/traffic.csv")
    parser.add_argument("--model", default="models/cgan_generator.pt")
    parser.add_argument("--fake-per-class", type=int, default=400)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/cnn_report.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_csv_data(csv_path)
    X = data["X"]
    classes = data["classes"]

    generator = Generator()
    generator.load_state_dict(torch.load(model_path, map_location="cpu"))
    generator.eval()

    report = {}
    for class_idx, name in enumerate(CLASS_NAMES):
        real_mask = classes == class_idx
        real_feats = to_feats(X[real_mask])

        onehot = np.zeros((args.fake_per_class, COND_DIM), dtype=np.float32)
        onehot[:, class_idx] = 1.0
        z = torch.randn(args.fake_per_class, Z_DIM, SEQ_LEN)
        with torch.no_grad():
            fake_norm = generator(z, torch.from_numpy(onehot)).numpy()
        fake_feats = to_feats(fake_norm)

        n_real = real_feats.shape[0]
        n_fake = fake_feats.shape[0]
        if n_real < 2 or n_fake < 2:
            report[name] = {"mean_auc": None, "folds": [], "note": "样本不足"}
            print(f"{name:10s}  样本不足，跳过")
            continue

        n = min(n_real, n_fake)
        x = np.concatenate([real_feats[:n], fake_feats[:n]], axis=0).astype(np.float32)
        y = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        fold_aucs = []
        for train_idx, test_idx in skf.split(x, y):
            model = CnnDetector()
            train_fold(model, x[train_idx], y[train_idx])
            proba = predict(model, x[test_idx])
            if len(np.unique(y[test_idx])) < 2:
                fold_aucs.append(0.5)
            else:
                fold_aucs.append(float(roc_auc_score(y[test_idx], proba)))
        report[name] = {
            "mean_auc": round(float(np.mean(fold_aucs)), 4),
            "std_auc": round(float(np.std(fold_aucs)), 4),
            "folds": [round(v, 4) for v in fold_aucs],
        }
        print(
            f"{name:10s}  1D-CNN AUC = {report[name]['mean_auc']:.4f} ± "
            f"{report[name]['std_auc']:.4f}  folds={report[name]['folds']}"
        )

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {output}")


if __name__ == "__main__":
    main()
