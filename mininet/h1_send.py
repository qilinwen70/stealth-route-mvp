#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import socket
import time

for p in [20001, 20002, 20003, 20004]:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", p))
    s.sendto(b"x" * 1000, ("10.0.0.2", 9999))
    s.close()
    time.sleep(0.2)
