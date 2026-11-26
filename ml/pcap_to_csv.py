#!/usr/bin/env python3
"""把本地 PCAP 转成 train_cgan.py 可读取的逐包序列 CSV。"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scapy.all import IP, TCP, UDP, rdpcap


SEQ_LEN = 50


def flow_key(pkt):
    if IP not in pkt:
        return None
    ip = pkt[IP]
    if TCP in pkt:
        proto = "tcp"
        sport, dport = int(pkt[TCP].sport), int(pkt[TCP].dport)
    elif UDP in pkt:
        proto = "udp"
        sport, dport = int(pkt[UDP].sport), int(pkt[UDP].dport)
    else:
        return None
    a = (str(ip.src), sport)
    b = (str(ip.dst), dport)
    return (a, b, proto)


def canonical_key(key):
    a, b, proto = key
    return (min(a, b), max(a, b), proto)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="datasets/local")
    parser.add_argument("--output", default="datasets/local/traffic.csv")
    parser.add_argument("--stride", type=int, default=25)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    input_dir = root / args.input_dir
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    sequence_id = 0
    flow_id = 0
    for pcap_path in sorted(input_dir.glob("*.pcap")):
        stem = pcap_path.stem
        class_name = None
        for candidate in {"video", "web", "heartbeat"}:
            if stem == candidate or stem.startswith(candidate + "_"):
                class_name = candidate
                break
        if class_name is None:
            continue

        packets = rdpcap(str(pcap_path))
        flows = defaultdict(list)
        for pkt in packets:
            key = flow_key(pkt)
            if key is None:
                continue
            flows[canonical_key(key)].append(pkt)

        for _, flow in flows.items():
            if len(flow) < SEQ_LEN:
                continue
            current_flow_id = flow_id
            flow_id += 1
            first_key = flow_key(flow[0])
            first_src = first_key[0] if first_key else None
            flow.sort(key=lambda p: float(p.time))
            prev_time = None
            packets_seq = []
            for pkt in flow:
                key = flow_key(pkt)
                if key is None:
                    continue
                direction = 1 if key[0] == first_src else -1
                size = min(int(pkt[IP].len), 1500)
                t = float(pkt.time)
                ipd_ms = 0.0 if prev_time is None else max(0.0, (t - prev_time) * 1000.0)
                prev_time = t
                packets_seq.append((size, ipd_ms, direction))

            for start in range(0, len(packets_seq) - SEQ_LEN + 1, args.stride):
                window = packets_seq[start : start + SEQ_LEN]
                if len(window) < SEQ_LEN:
                    break
                for seq, (size, ipd_ms, direction) in enumerate(window):
                    rows.append(
                        {
                            "class": class_name,
                            "flow_id": current_flow_id,
                            "sequence_id": sequence_id,
                            "seq": seq,
                            "size": size,
                            "ipd_ms": round(ipd_ms, 6),
                            "dir": direction,
                        }
                    )
                sequence_id += 1

    if not rows:
        raise SystemExit("没有找到可用的 TCP/UDP 流，检查 PCAP 文件和过滤条件")

    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    print(f"写入 {output}")
    print(df.groupby("class")["sequence_id"].nunique().to_string())


if __name__ == "__main__":
    main()
