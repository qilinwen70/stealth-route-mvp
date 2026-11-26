#!/usr/bin/env python3
"""对数分箱 + softmax 预测的自回归生成器。

包长和 IPD 都离散化成区间，用 softmax 预测类别，采样后还原，
从而更好地拟合真实流量的长尾分布。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train_cgan import CLASS_NAMES, COND_DIM, SEQ_LEN  # noqa: E402

SIZE_BINS = 32
IPD_BINS = 32
STAT_DIM = 5
COND_TOTAL = COND_DIM + STAT_DIM
IPD_LOG_SCALE = 12.0


def quantile_edges(values: np.ndarray, k: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, k + 1)
    edges = np.quantile(values, qs)
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    return edges


def to_bin(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)


def bin_center(edges: np.ndarray, idx: np.ndarray) -> np.ndarray:
    idx = np.clip(idx, 0, len(edges) - 2)
    return (edges[idx] + edges[idx + 1]) / 2.0


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation, padding=self.pad)

    def forward(self, x):
        y = self.conv(x)
        if self.pad > 0:
            y = y[:, :, : -self.pad]
        return x + torch.tanh(y)


class WaveGen(nn.Module):
    def __init__(self, cond_embed=16, channels=64):
        super().__init__()
        self.cond_embed = nn.Linear(COND_TOTAL, cond_embed)
        self.in_conv = nn.Conv1d(3 + cond_embed, channels, 1)
        self.blocks = nn.ModuleList([CausalBlock(channels, d) for d in (1, 2, 4, 8)])
        self.out_conv = nn.Conv1d(channels, SIZE_BINS + IPD_BINS + 1, 1)

    def forward(self, x, cond):
        ce = self.cond_embed(cond).unsqueeze(2).expand(-1, -1, x.shape[1])
        h = torch.cat([x.transpose(1, 2), ce], dim=1)
        h = self.in_conv(h)
        for block in self.blocks:
            h = block(h)
        out = self.out_conv(h).transpose(1, 2)
        logits_size = out[:, :, :SIZE_BINS]
        logits_ipd = out[:, :, SIZE_BINS : SIZE_BINS + IPD_BINS]
        p_up = torch.sigmoid(out[:, :, -1:])
        return logits_size, logits_ipd, p_up


def load_real(csv_path: Path):
    df = pd.read_csv(csv_path)
    seqs = {name: [] for name in CLASS_NAMES}
    for (class_name, seq_id), group in df.groupby(["class", "sequence_id"]):
        if class_name not in seqs or len(group) < SEQ_LEN:
            continue
        group = group.sort_values("seq").head(SEQ_LEN)
        size = group["size"].to_numpy(dtype=np.float64)
        ipd = group["ipd_ms"].to_numpy(dtype=np.float64)
        direction = np.where(group["dir"].to_numpy(dtype=np.float64) > 0, 1.0, 0.0)
        size_norm = (size - 40.0) / (1460.0 - 40.0) * 2.0 - 1.0
        ipd_log = np.log1p(ipd)
        seqs[class_name].append((size_norm, ipd_log, direction))

    size_edges = quantile_edges(
        np.concatenate([v[0].ravel() for v in seqs[CLASS_NAMES[0]]]), SIZE_BINS
    ) if seqs else None
    # 用全局数据拟合分箱，而不是只用一个类
    all_size = np.concatenate([np.asarray([s[0] for s in seqs[n]]).ravel() for n in CLASS_NAMES])
    all_ipd = np.concatenate([np.asarray([s[1] for s in seqs[n]]).ravel() for n in CLASS_NAMES])
    size_edges = quantile_edges(all_size, SIZE_BINS)
    ipd_edges = quantile_edges(all_ipd, IPD_BINS)

    x_parts, cond_parts, stat_pool = [], [], {n: [] for n in CLASS_NAMES}
    for class_idx, name in enumerate(CLASS_NAMES):
        arr_size = np.asarray([s[0] for s in seqs[name]], dtype=np.float32)
        arr_ipd = np.asarray([s[1] for s in seqs[name]], dtype=np.float32)
        arr_dir = np.asarray([s[2] for s in seqs[name]], dtype=np.float32)
        x = np.stack([arr_size, arr_ipd / IPD_LOG_SCALE, arr_dir], axis=2)
        onehot = np.zeros((x.shape[0], COND_DIM), dtype=np.float32)
        onehot[:, class_idx] = 1.0
        stats = np.stack(
            [
                arr_size.mean(axis=1),
                arr_size.std(axis=1),
                arr_ipd.mean(axis=1) / IPD_LOG_SCALE,
                arr_ipd.std(axis=1) / IPD_LOG_SCALE,
                arr_dir.mean(axis=1),
            ],
            axis=1,
        ).astype(np.float32)
        cond = np.concatenate([onehot, stats], axis=1)
        x_parts.append(x)
        cond_parts.append(cond)
        stat_pool[name] = stats
    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(cond_parts, axis=0),
        stat_pool,
        size_edges,
        ipd_edges,
    )


def train_one_epoch(model, opt, x, cond, size_idx, ipd_idx, batch):
    model.train()
    n = x.shape[0]
    order = np.random.permutation(n)
    total = 0.0
    for start in range(0, n, batch):
        bidx = order[start : start + batch]
        xb = torch.from_numpy(x[bidx])
        cb = torch.from_numpy(cond[bidx])
        start_token = torch.zeros(xb.shape[0], 1, xb.shape[2])
        x_in = torch.cat([start_token, xb[:, :-1, :]], dim=1)
        ls, li, p_up = model(x_in, cb)
        sz = torch.from_numpy(size_idx[bidx])
        iz = torch.from_numpy(ipd_idx[bidx])
        size_loss = nn.functional.cross_entropy(ls.reshape(-1, SIZE_BINS), sz.reshape(-1))
        ipd_loss = nn.functional.cross_entropy(li.reshape(-1, IPD_BINS), iz.reshape(-1))
        dir_loss = nn.functional.binary_cross_entropy(p_up, xb[:, :, 2:3])
        loss = size_loss + ipd_loss + dir_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / max(1, (n + batch - 1) // batch)


def generate(model, class_idx, count, stat_pool, size_edges, ipd_edges, rng):
    model.eval()
    onehot = np.zeros((count, COND_DIM), dtype=np.float32)
    onehot[:, class_idx] = 1.0
    pool = stat_pool[CLASS_NAMES[class_idx]]
    picked = pool[rng.integers(len(pool), size=count)] + rng.normal(0.0, 0.02, (count, STAT_DIM))
    cond = np.concatenate([onehot, picked.astype(np.float32)], axis=1)
    cond_t = torch.from_numpy(cond)
    buffer = torch.zeros(count, 1, 3)
    rows = []
    for t in range(SEQ_LEN):
        with torch.no_grad():
            ls, li, p_up = model(buffer, cond_t)
        size_dist = torch.softmax(ls[:, -1, :], dim=1)
        ipd_dist = torch.softmax(li[:, -1, :], dim=1)
        size_bin = torch.multinomial(size_dist, 1).squeeze(1).numpy()
        ipd_bin = torch.multinomial(ipd_dist, 1).squeeze(1).numpy()
        size_norm = bin_center(size_edges, size_bin)
        ipd_log = bin_center(ipd_edges, ipd_bin)
        ipd_ms = np.expm1(ipd_log)
        p = p_up[:, -1, 0].numpy()
        direction = np.where(p >= 0.5, 1, -1)
        for i in range(count):
            rows.append(
                {
                    "class": CLASS_NAMES[class_idx],
                    "flow_id": i,
                    "sequence_id": i,
                    "seq": t,
                    "size": int(round(float((size_norm[i] + 1.0) / 2.0 * (1460.0 - 40.0) + 40.0))),
                    "ipd_ms": round(float(ipd_ms[i]), 6),
                    "dir": int(direction[i]),
                }
            )
        next_feat = np.stack(
            [
                size_norm,
                ipd_log / IPD_LOG_SCALE,
                np.where(p >= 0.5, 1.0, 0.0),
            ],
            axis=1,
        ).astype(np.float32)
        buffer = torch.from_numpy(next_feat).unsqueeze(1)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/real_traffic.csv")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--output", default="datasets/ar3_generated.csv")
    parser.add_argument("--model", default="models/ar_generator3.pt")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / args.output
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / args.model
    output.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x, cond, stat_pool, size_edges, ipd_edges = load_real(csv_path)
    size_idx = to_bin(x[:, :, 0], size_edges)
    ipd_idx = to_bin(x[:, :, 1] * IPD_LOG_SCALE, ipd_edges)

    model = WaveGen()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, opt, x, cond, size_idx, ipd_idx, args.batch)
        if epoch % 25 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss={loss:.5f}")

    torch.save(model.state_dict(), model_path)

    rng = np.random.default_rng(args.seed)
    all_rows = []
    for class_idx in range(len(CLASS_NAMES)):
        all_rows.extend(
            generate(model, class_idx, args.n_per_class, stat_pool, size_edges, ipd_edges, rng)
        )
    generated = pd.DataFrame(all_rows)
    generated.to_csv(output, index=False)
    print(f"已生成 {len(generated)} 行 -> {output}")


if __name__ == "__main__":
    main()
