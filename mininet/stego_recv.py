#!/usr/bin/env python3
import socket
import struct
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY = b"0123456789abcdef0123456789abcdef"
SEED = 7
COPIES = 5
DELTA = 8
PORTS = [20001, 20002, 20003, 20004]
PLAN = "/home/wql/stealth_route_mvp/datasets/send_plan.txt"

sizes = [int(line) for line in open(PLAN) if line.strip()]

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 9999))
s.settimeout(8)
received = {}
deadline = time.time() + 8
while time.time() < deadline:
    try:
        data, addr = s.recvfrom(2000)
    except socket.timeout:
        break
    if len(data) < 2:
        continue
    seq = struct.unpack(">H", data[:2])[0]
    received[seq] = (addr[1], len(data))

groups = max(received.keys()) // COPIES + 1 if received else 0
votes = [[] for _ in range(groups * 4)]
for seq, (port, size) in received.items():
    g = seq // COPIES
    rot = (SEED + g) % 4
    base = min(sizes[g % len(sizes)], 1400)
    cands = [base, base + DELTA, base + 2 * DELTA, base + 3 * DELTA]
    if port in PORTS:
        path_bits = (PORTS.index(port) - rot) % 4
    else:
        continue
    if size in cands:
        size_bits = (cands.index(size) - rot) % 4
    else:
        continue
    votes[g * 4 + 0].append((size_bits >> 1) & 1)
    votes[g * 4 + 1].append(size_bits & 1)
    votes[g * 4 + 2].append((path_bits >> 1) & 1)
    votes[g * 4 + 3].append(path_bits & 1)

bits = []
for pos in range(groups * 4):
    if not votes[pos]:
        bits.append(-1)
    else:
        bits.append(1 if sum(votes[pos]) > len(votes[pos]) / 2.0 else 0)

enc_len = 0
for b in range(16):
    if b < len(bits) and bits[b] == 1:
        enc_len |= (1 << b)
enc_len = min(enc_len, (len(bits) - 16) // 8)
enc_bits = []
for b in range(enc_len * 8):
    idx = 16 + b
    enc_bits.append(1 if idx < len(bits) and bits[idx] == 1 else 0)
out = bytearray()
for base in range(0, len(enc_bits), 8):
    c = 0
    for b in range(8):
        if enc_bits[base + b]:
            c |= (1 << b)
    out.append(c)

try:
    nonce = bytes(out[:12])
    ct = bytes(out[12:])
    text = AESGCM(KEY).decrypt(nonce, ct, None).decode("utf-8")
except Exception as exc:
    text = "ERR " + repr(exc)

with open("/tmp/stego_recv.txt", "w") as f:
    f.write(text)
print("groups_received=%d" % (sum(1 for v in votes if v) // 4))
