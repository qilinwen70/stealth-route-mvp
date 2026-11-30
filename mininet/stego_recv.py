#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import socket
import struct
import time

SEED = 7
CANDS = [100, 300, 500, 700]
PORTS = [20001, 20002, 20003, 20004]
PACKETS = 14  # (16 + 8*len("HELLO") + padding) / 4

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 9999))
s.settimeout(8)

bits = [-1] * (PACKETS * 4)
received = {}
deadline = time.time() + 8
while len(received) < PACKETS and time.time() < deadline:
    try:
        data, addr = s.recvfrom(2000)
    except socket.timeout:
        break
    if len(data) < 2:
        continue
    idx = struct.unpack(">H", data[:2])[0]
    if idx >= PACKETS:
        continue
    received[idx] = (addr[1], len(data))

for idx in range(PACKETS):
    if idx not in received:
        continue
    port, size = received[idx]
    rot = (SEED + idx) % 4
    if port in PORTS:
        path_bits = (PORTS.index(port) - rot) % 4
    else:
        continue
    if size in CANDS:
        size_bits = (CANDS.index(size) - rot) % 4
    else:
        continue
    bits[idx * 4 + 0] = size_bits & 1
    bits[idx * 4 + 1] = (size_bits >> 1) & 1
    bits[idx * 4 + 2] = path_bits & 1
    bits[idx * 4 + 3] = (path_bits >> 1) & 1

try:
    msg_len = 0
    for b in range(16):
        if bits[b] == 1:
            msg_len |= (1 << b)
    if msg_len < 0 or msg_len > 100:
        msg_len = 0
    out = []
    for b in range(msg_len * 8):
        idx = 16 + b
        if idx >= len(bits):
            break
        out.append("1" if bits[idx] == 1 else "0")
    text = ""
    for base in range(0, len(out), 8):
        c = 0
        for b in range(8):
            if out[base + b] == "1":
                c |= (1 << b)
        text += chr(c)
except Exception as exc:
    text = "ERR " + repr(exc)

with open("/tmp/stego_recv.txt", "w") as f:
    f.write(text)
