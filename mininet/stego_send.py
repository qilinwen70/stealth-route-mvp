#!/usr/bin/env python3
import os
import socket
import struct
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY = b"0123456789abcdef0123456789abcdef"
SECRET = b"HELLO STEALTH ROUTE"
SEED = 7
COPIES = 5
DELTA = 8
PORTS = [20001, 20002, 20003, 20004]
PLAN = "/home/wql/stealth_route_mvp/datasets/send_plan.txt"

sizes = [int(line) for line in open(PLAN) if line.strip()]

nonce = os.urandom(12)
ciphertext = AESGCM(KEY).encrypt(nonce, SECRET, None)
enc = nonce + ciphertext

bits = []
length = len(enc)
for b in range(16):
    bits.append((length >> b) & 1)
for byte in enc:
    for b in range(8):
        bits.append((byte >> b) & 1)
while len(bits) % 4:
    bits.append(0)

packets = len(bits) // 4
for g in range(packets):
    base = min(sizes[g % len(sizes)], 1400)
    cands = [base, base + DELTA, base + 2 * DELTA, base + 3 * DELTA]
    size_bits = bits[g * 4] * 2 + bits[g * 4 + 1]
    path_bits = bits[g * 4 + 2] * 2 + bits[g * 4 + 3]
    rot = (SEED + g) % 4
    size = min(1500, cands[(size_bits + rot) % 4])
    port = PORTS[(path_bits + rot) % 4]
    for rep in range(COPIES):
        seq = g * COPIES + rep
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("", port))
        payload = struct.pack(">H", seq) + b"x" * (size - 2)
        s.sendto(payload, ("10.0.0.2", 9999))
        s.close()
        time.sleep(0.01)
print("sent %d packets" % (packets * COPIES))
