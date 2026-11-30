#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import socket

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 9999))
s.settimeout(8)
out = open("/tmp/h2_recv.txt", "w")
for _ in range(4):
    try:
        data, addr = s.recvfrom(2000)
        out.write("%d %d\n" % (addr[1], len(data)))
    except socket.timeout:
        out.write("timeout\n")
        break
out.close()
