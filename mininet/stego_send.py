#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import socket
import struct
import time

SECRET = "HELLO"
SEED = 7
CANDS = [100, 300, 500, 700]
PORTS = [20001, 20002, 20003, 20004]
COPIES = 3


def bytes_to_bits(s):
    bits = []
    for ch in s:
        c = ord(ch)
        for b in range(8):
            bits.append((c >> b) & 1)
    return bits


bits = []
length = len(SECRET)
for b in range(16):
    bits.append((length >> b) & 1)
bits.extend(bytes_to_bits(SECRET))
while len(bits) % 4 != 0:
    bits.append(0)

packets = len(bits) / 4
for g in range(packets):
    size_bits = bits[g * 4] * 2 + bits[g * 4 + 1]
    path_bits = bits[g * 4 + 2] * 2 + bits[g * 4 + 3]
    rot = (SEED + g) % 4
    size = CANDS[(size_bits + rot) % 4]
    port = PORTS[(path_bits + rot) % 4]
    for rep in range(COPIES):
        seq = g * COPIES + rep
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("", port))
        payload = struct.pack(">H", seq) + b"x" * (size - 2)
        s.sendto(payload, ("10.0.0.2", 9999))
        s.close()
        time.sleep(0.01)
print("sent %d packets" % packets)
