#!/usr/bin/env python3
"""训练轻量条件 GAN，并生成“攻击检测器”评估报告。

这是 MVP 的下一步：用条件 cGAN 替代 C++ 里的高斯统计模板。
默认使用合成的三类流量序列训练；如果提供了 --csv 参数，则优先读取真实
PCAP 特征（列：class,seq,size,ipd_ms,dir）。
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.autograd as autograd
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


SEQ_LEN = 50
FEAT_DIM = 3
OUT_DIM = SEQ_LEN * FEAT_DIM
COND_DIM = 3
Z_DIM = 16

# 归一化常量：包长映射到 [-1,1]，IPD 用 log1p 后映射到 [-1,1]。
SIZE_LO = 40.0
SIZE_HI = 1460.0
IPD_MAX_LOG = math.log1p(2000.0)

CLASS_NAMES = ["video", "web", "heartbeat"]
TEMPLATES = {
    "video": (1050.0, 180.0, 8.0, 2.5, 0.72),
    "web": (520.0, 220.0, 24.0, 9.0, 0.55),
    "heartbeat": (90.0, 18.0, 900.0, 120.0, 0.50),
}


def size_to_norm(size: np.ndarray) -> np.ndarray:
    return ((size - SIZE_LO) / (SIZE_HI - SIZE_LO)) * 2.0 - 1.0


def norm_to_size(x: np.ndarray) -> np.ndarray:
    return (x + 1.0) / 2.0 * (SIZE_HI - SIZE_LO) + SIZE_LO


def ipd_to_norm(ipd_ms: np.ndarray) -> np.ndarray:
    return (np.log1p(ipd_ms) / IPD_MAX_LOG) * 2.0 - 1.0


def norm_to_ipd(x: np.ndarray) -> np.ndarray:
    return np.expm1((x + 1.0) / 2.0 * IPD_MAX_LOG)


def generate_synthetic_data(samples_per_class: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    X = []
    C = []
    classes = []
    for class_idx, name in enumerate(CLASS_NAMES):
        size_mean, size_std, ipd_mean, ipd_std, up_frac = TEMPLATES[name]
        onehot = np.zeros(COND_DIM, dtype=np.float32)
        onehot[class_idx] = 1.0
        for _ in range(samples_per_class):
            size = np.clip(rng.normal(size_mean, size_std, SEQ_LEN), SIZE_LO, SIZE_HI)
            ipd = np.maximum(0.5, rng.normal(ipd_mean, ipd_std, SEQ_LEN))
            direction = np.where(rng.random(SEQ_LEN) < up_frac, 1.0, -1.0)
            feats = np.stack(
                [size_to_norm(size), ipd_to_norm(ipd), direction], axis=1
            ).reshape(-1)
            X.append(feats)
            C.append(onehot)
            classes.append(class_idx)
    return {
        "X": np.asarray(X, dtype=np.float32),
        "C": np.asarray(C, dtype=np.float32),
        "classes": np.asarray(classes, dtype=np.int64),
    }


def load_csv_data(csv_path: Path) -> dict:
    """读取 PCAP 转换得到的逐包序列 CSV，并切成长度 SEQ_LEN 的样本。"""
    df = pd.read_csv(csv_path)
    required = {"class", "sequence_id", "seq", "size", "ipd_ms", "dir"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少列: {sorted(missing)}")

    class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    X = []
    C = []
    classes = []
    for (class_name, seq_id), group in df.groupby(["class", "sequence_id"]):
        if class_name not in class_to_idx or len(group) < SEQ_LEN:
            continue
        group = group.sort_values("seq").head(SEQ_LEN)
        if len(group) < SEQ_LEN:
            continue
        size = group["size"].to_numpy(dtype=np.float32)
        ipd = group["ipd_ms"].to_numpy(dtype=np.float32)
        direction = group["dir"].to_numpy(dtype=np.float32)
        feats = np.stack(
            [size_to_norm(size), ipd_to_norm(ipd), np.where(direction > 0, 1.0, -1.0)],
            axis=1,
        ).reshape(-1)
        onehot = np.zeros(COND_DIM, dtype=np.float32)
        onehot[class_to_idx[class_name]] = 1.0
        X.append(feats)
        C.append(onehot)
        classes.append(class_to_idx[class_name])

    if not X:
        raise SystemExit("CSV 中没有足够的序列样本")
    return {
        "X": np.asarray(X, dtype=np.float32),
        "C": np.asarray(C, dtype=np.float32),
        "classes": np.asarray(classes, dtype=np.int64),
    }


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv1d(Z_DIM + COND_DIM, 128, 3, 1, 1)),
            nn.ReLU(),
            nn.utils.spectral_norm(nn.Conv1d(128, 256, 3, 1, 1)),
            nn.ReLU(),
            nn.utils.spectral_norm(nn.Conv1d(256, 128, 3, 1, 1)),
            nn.ReLU(),
            nn.utils.spectral_norm(nn.Conv1d(128, FEAT_DIM, 3, 1, 1)),
            nn.Tanh(),
        )

    def forward(self, z, c):
        c = c.unsqueeze(2).expand(-1, -1, z.shape[2])
        x = torch.cat([z, c], dim=1)
        x = self.main(x)
        return x.transpose(1, 2).reshape(-1, OUT_DIM)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv1d(FEAT_DIM + COND_DIM, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv1d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv1d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv1d(256, 1, 4, 2, 1)),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, c):
        x = x.view(-1, FEAT_DIM, SEQ_LEN)
        c = c.unsqueeze(2).expand(-1, -1, SEQ_LEN)
        x = torch.cat([x, c], dim=1)
        x = self.main(x)
        x = self.pool(x).squeeze(2)
        return x


def gradient_penalty(discriminator, real, fake, cond, lambda_gp=10.0):
    batch = real.shape[0]
    alpha = torch.rand(batch, 1)
    interp = alpha * real + (1.0 - alpha) * fake
    interp.requires_grad_(True)
    d_interp = discriminator(interp, cond)
    grads = autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
    return lambda_gp * gp


def sequence_features(raw: np.ndarray) -> np.ndarray:
    """从 (N, L, 3) 原始序列构造检测器特征。raw 的第三维为 size/ipd/dir。"""
    size = raw[:, :, 0]
    ipd = raw[:, :, 1]
    direction = raw[:, :, 2]
    feats = [
        size.mean(axis=1),
        size.std(axis=1),
        ipd.mean(axis=1),
        ipd.std(axis=1),
        (direction > 0).mean(axis=1),
    ]
    size_edges = np.linspace(SIZE_LO, SIZE_HI, 6)
    for i in range(5):
        feats.append(((size >= size_edges[i]) & (size < size_edges[i + 1])).mean(axis=1))
    ipd_edges = np.linspace(0.0, IPD_MAX_LOG, 6)
    log_ipd = np.log1p(ipd)
    for i in range(5):
        feats.append(((log_ipd >= ipd_edges[i]) & (log_ipd < ipd_edges[i + 1])).mean(axis=1))
    return np.stack(feats, axis=1)


def evaluate_classifier(real_raw: np.ndarray, fake_raw: np.ndarray, seed: int):
    real_feats = sequence_features(real_raw)
    fake_feats = sequence_features(fake_raw)
    n_real = real_feats.shape[0]
    n_fake = fake_feats.shape[0]

    rng = np.random.default_rng(seed)
    real_idx = rng.permutation(n_real)
    fake_idx = rng.permutation(n_fake)

    n_train_real = max(1, n_real // 2)
    n_train_fake = max(1, n_fake // 2)
    train_real = real_feats[real_idx[:n_train_real]]
    test_real = real_feats[real_idx[n_train_real:]]
    train_fake = fake_feats[fake_idx[:n_train_fake]]
    test_fake = fake_feats[fake_idx[n_train_fake:]]

    X_train = np.vstack([train_real, train_fake])
    y_train = np.hstack([np.zeros(train_real.shape[0]), np.ones(train_fake.shape[0])])
    X_test = np.vstack([test_real, test_fake])
    y_test = np.hstack([np.zeros(test_real.shape[0]), np.ones(test_fake.shape[0])])

    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    return auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_dir = root / args.model_dir
    results_dir = root / args.results_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 数据：提供了 --csv 就读取真实抓包，否则使用合成数据。
    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.is_absolute():
            csv_path = root / csv_path
        data = load_csv_data(csv_path)
    else:
        data = generate_synthetic_data(args.samples, args.seed)
    X = data["X"]
    C = data["C"]
    raw = X.reshape(-1, SEQ_LEN, FEAT_DIM).copy()
    raw[:, :, 0] = norm_to_size(raw[:, :, 0])
    raw[:, :, 1] = norm_to_ipd(raw[:, :, 1])

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(C),
    )
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True)

    generator = Generator()
    discriminator = Discriminator()
    g_opt = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))

    # 方向是离散 ±1 信号，不由 GAN 回归，而是按目标应用的上行比例采样，
    # 避免生成器把方向坍缩成固定值。
    up_fracs = torch.tensor(
        [TEMPLATES[name][4] for name in CLASS_NAMES], dtype=torch.float32
    )

    for epoch in range(1, args.epochs + 1):
        g_loss_sum = 0.0
        d_loss_sum = 0.0
        batches = 0
        for real, cond in loader:
            batch = real.shape[0]
            z = torch.randn(batch, Z_DIM, SEQ_LEN)
            fake = generator(z, cond)
            up = cond @ up_fracs
            direction = torch.where(
                torch.rand(batch, SEQ_LEN) < up.unsqueeze(1),
                torch.tensor(1.0),
                torch.tensor(-1.0),
            )
            fake_send = fake.clone()
            fake_send[:, 2::3] = direction

            d_real = discriminator(real, cond)
            d_fake = discriminator(fake_send.detach(), cond)
            gp = gradient_penalty(discriminator, real, fake_send.detach(), cond)
            d_loss = -d_real.mean() + d_fake.mean() + gp
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()

            if batches % 5 == 0:
                z = torch.randn(batch, Z_DIM, SEQ_LEN)
                fake = generator(z, cond)
                up = cond @ up_fracs
                direction = torch.where(
                    torch.rand(batch, SEQ_LEN) < up.unsqueeze(1),
                    torch.tensor(1.0),
                    torch.tensor(-1.0),
                )
                fake_send = fake.clone()
                fake_send[:, 2::3] = direction
                fake3 = fake.view(batch, SEQ_LEN, FEAT_DIM)
                real3 = real.view(batch, SEQ_LEN, FEAT_DIM)
                moment_loss = (
                    (fake3[:, :, 0].std(dim=1) - real3[:, :, 0].std(dim=1)).abs().mean()
                    + (fake3[:, :, 1].std(dim=1) - real3[:, :, 1].std(dim=1)).abs().mean()
                )
                g_loss = -discriminator(fake_send, cond).mean() + 5.0 * moment_loss
                g_opt.zero_grad()
                g_loss.backward()
                g_opt.step()
            else:
                g_loss = torch.zeros(1)

            d_loss_sum += d_loss.item()
            g_loss_sum += g_loss.item()
            batches += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"epoch {epoch:3d}  d_loss={d_loss_sum / batches:.4f}  "
                f"g_loss={g_loss_sum / batches:.4f}"
            )

    model_path = model_dir / "cgan_generator.pt"
    torch.save(generator.state_dict(), model_path)

    # 用训练好的生成器为每个类别生成 1000 条序列，并做分布距离 + 检测评估。
    generator.eval()
    report = {"model": str(model_path), "samples_per_class": args.samples, "epochs": args.epochs}
    for class_idx, name in enumerate(CLASS_NAMES):
        onehot = np.zeros((1000, COND_DIM), dtype=np.float32)
        onehot[:, class_idx] = 1.0
        cond_t = torch.from_numpy(onehot)
        z = torch.randn(1000, Z_DIM, SEQ_LEN)
        with torch.no_grad():
            fake_norm = generator(z, cond_t).numpy()
        fake_raw = fake_norm.reshape(-1, SEQ_LEN, FEAT_DIM).copy()
        fake_raw[:, :, 0] = norm_to_size(fake_raw[:, :, 0])
        fake_raw[:, :, 1] = norm_to_ipd(fake_raw[:, :, 1])
        up_frac = TEMPLATES[name][4]
        dir_rng = np.random.default_rng(args.seed + class_idx)
        fake_raw[:, :, 2] = np.where(
            dir_rng.random((1000, SEQ_LEN)) < up_frac, 1.0, -1.0
        )

        real_mask = data["classes"] == class_idx
        real_raw = raw[real_mask]

        auc = evaluate_classifier(real_raw, fake_raw, args.seed + class_idx)
        real_size = real_raw[:, :, 0]
        fake_size = fake_raw[:, :, 0]
        real_ipd = real_raw[:, :, 1]
        fake_ipd = fake_raw[:, :, 1]

        report[name] = {
            "detector_auc": round(float(auc), 4),
            "size_mean_diff": round(float(np.mean(fake_size) - np.mean(real_size)), 2),
            "size_std_diff": round(float(np.std(fake_size) - np.std(real_size)), 2),
            "log_ipd_mean_diff": round(
                float(np.mean(np.log1p(fake_ipd)) - np.mean(np.log1p(real_ipd))), 4
            ),
        }
        print(
            f"{name:10s}  检测器AUC={auc:.4f}  "
            f"包长均值差={report[name]['size_mean_diff']:.2f}  "
            f"包长标准差差={report[name]['size_std_diff']:.2f}"
        )

    report_path = results_dir / "gan_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
