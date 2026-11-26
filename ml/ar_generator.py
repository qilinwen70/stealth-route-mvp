#!/usr/bin/env python3
"""流内自回归生成器（轻量 WaveNet 风格）。

用因果卷积学习包长、IPD、方向的时序依赖，替代逐包独立采样，
保留真实流量中的包长自相关和上下行交替结构。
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

from ml.train_cgan import (  # noqa: E402
    CLASS_NAMES,
    COND_DIM,
    SEQ_LEN,
    ipd_to_norm,
    norm_to_ipd,
    norm_to_size,
    size_to_norm,
)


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
        self.cond_embed = nn.Linear(COND_DIM, cond_embed)
        self.in_conv = nn.Conv1d(3 + cond_embed, channels, 1)
        self.blocks = nn.ModuleList(
            [CausalBlock(channels, d) for d in (1, 2, 4, 8)]
        )
        self.out_conv = nn.Conv1d(channels, 3, 1)

    def forward(self, x, cond):
        # x: (B, L, 3), cond: (B, COND_DIM)
        ce = self.cond_embed(cond).unsqueeze(2).expand(-1, -1, x.shape[1])
        h = torch.cat([x.transpose(1, 2), ce], dim=1)
        h = self.in_conv(h)
        for block in self.blocks:
            h = block(h)
        out = self.out_conv(h).transpose(1, 2)  # (B, L, 3)
        size = torch.tanh(out[:, :, 0:1])
        ipd = torch.tanh(out[:, :, 1:2])
        p_up = torch.sigmoid(out[:, :, 2:3])
        return torch.cat([size, ipd, p_up], dim=2)


def load_real_sequences(csv_path: Path):
    df = pd.read_csv(csv_path)
    seqs = {name: [] for name in CLASS_NAMES}
    for (class_name, seq_id), group in df.groupby(["class", "sequence_id"]):
        if class_name not in seqs or len(group) < SEQ_LEN:
            continue
        group = group.sort_values("seq").head(SEQ_LEN)
        size = size_to_norm(group["size"].to_numpy(dtype=np.float32))
        ipd = ipd_to_norm(group["ipd_ms"].to_numpy(dtype=np.float32))
        direction = np.where(group["dir"].to_numpy(dtype=np.float32) > 0, 1.0, 0.0)
        seq = np.stack([size, ipd, direction], axis=1)
        seqs[class_name].append(seq)
    return {k: np.asarray(v, dtype=np.float32) for k, v in seqs.items()}


def train_one_epoch(model, opt, x, cond, batch):
    model.train()
    n = x.shape[0]
    idx = np.random.permutation(n)
    total = 0.0
    for start in range(0, n, batch):
        bidx = idx[start : start + batch]
        xb = torch.from_numpy(x[bidx])
        cb = torch.from_numpy(cond[bidx])
        start_token = torch.zeros(xb.shape[0], 1, xb.shape[2])
        x_in = torch.cat([start_token, xb[:, :-1, :]], dim=1)
        out = model(x_in, cb)
        size_loss = nn.functional.mse_loss(out[:, :, 0], xb[:, :, 0])
        ipd_loss = nn.functional.mse_loss(out[:, :, 1], xb[:, :, 1])
        dir_loss = nn.functional.binary_cross_entropy(out[:, :, 2], xb[:, :, 2])
        loss = size_loss + ipd_loss + dir_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / max(1, (n + batch - 1) // batch)


def generate(model, class_idx, count, device):
    model.eval()
    cond = np.zeros((count, COND_DIM), dtype=np.float32)
    cond[:, class_idx] = 1.0
    cond_t = torch.from_numpy(cond)
    buffer = torch.zeros(count, 1, 3)
    rows = []
    for t in range(SEQ_LEN):
        with torch.no_grad():
            out = model(buffer, cond_t)
        last = out[:, -1:, :]
        size_norm = last[:, :, 0].numpy()
        ipd_norm = last[:, :, 1].numpy()
        p_up = last[:, :, 2].numpy()
        size = norm_to_size(size_norm)
        ipd = norm_to_ipd(ipd_norm)
        direction = np.where(p_up >= 0.5, 1, -1)
        for i in range(count):
            rows.append(
                {
                    "class": CLASS_NAMES[class_idx],
                    "flow_id": i,
                    "sequence_id": i,
                    "seq": t,
                    "size": int(round(float(size[i, 0]))),
                    "ipd_ms": round(float(ipd[i, 0]), 6),
                    "dir": int(direction[i, 0]),
                }
            )
        next_feat = np.stack(
            [
                size_norm[:, 0],
                ipd_norm[:, 0],
                np.where(p_up[:, 0] >= 0.5, 1.0, 0.0),
            ],
            axis=1,
        )
        buffer = torch.from_numpy(next_feat.astype(np.float32)).unsqueeze(1)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="datasets/real_traffic.csv")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--output", default="datasets/ar_generated.csv")
    parser.add_argument("--model", default="models/ar_generator.pt")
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

    seqs = load_real_sequences(csv_path)
    x_parts = []
    cond_parts = []
    for class_idx, name in enumerate(CLASS_NAMES):
        arr = seqs[name]
        onehot = np.zeros((arr.shape[0], COND_DIM), dtype=np.float32)
        onehot[:, class_idx] = 1.0
        x_parts.append(arr)
        cond_parts.append(onehot)
    x = np.concatenate(x_parts, axis=0)
    cond = np.concatenate(cond_parts, axis=0)

    model = WaveGen()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, opt, x, cond, args.batch)
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss={loss:.5f}")

    torch.save(model.state_dict(), model_path)

    all_rows = []
    for class_idx in range(len(CLASS_NAMES)):
        all_rows.extend(generate(model, class_idx, args.n_per_class, "cpu"))
    generated = pd.DataFrame(all_rows)
    generated.to_csv(output, index=False)
    print(f"已生成 {len(generated)} 行 -> {output}")


if __name__ == "__main__":
    main()
