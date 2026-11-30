# -*- coding: utf-8 -*-
#!/usr/bin/env python2

import time

from mininet.net import Mininet
from mininet.node import RemoteController
from mininet.topo import Topo


class FourPathTopo(Topo):
    def build(self):
        h1 = self.addHost("h1")
        h2 = self.addHost("h2")
        s1 = self.addSwitch("s1", dpid="0000000000000001")
        s2 = self.addSwitch("s2", dpid="0000000000000002")
        self.addLink(h1, s1)
        self.addLink(h2, s2)
        for i in range(4):
            m = self.addSwitch("m%d" % (i + 1), dpid=("%016x" % (i + 3)))
            self.addLink(s1, m)
            self.addLink(m, s2)


def main():
    topo = FourPathTopo()
    ctrl = lambda name: RemoteController(name, ip="127.0.0.1", port=6653)
    net = Mininet(topo=topo, controller=ctrl, autoSetMacs=True)
    net.start()
    h1 = net.get("h1")
    h2 = net.get("h2")
    h2.cmd("rm -f /tmp/stego_recv.txt /tmp/recv_out.txt /tmp/recv_err.txt")
    recv_proc = h2.popen(
        "python3",
        "/home/wql/stealth_route_mvp/mininet/stego_recv.py",
        stdout=open("/tmp/recv_out.txt", "w"),
        stderr=open("/tmp/recv_err.txt", "w"),
    )
    time.sleep(0.5)
    h1.cmd("ping -c 1 10.0.0.2")
    time.sleep(1)
    h1.cmd("python3 /home/wql/stealth_route_mvp/mininet/stego_send.py")
    recv_proc.wait()
    print("=== decoded message ===")
    print(h2.cmd("cat /tmp/stego_recv.txt"))
    print("=== receiver stdout ===")
    print(h2.cmd("cat /tmp/recv_out.txt"))
    print("=== receiver stderr ===")
    print(h2.cmd("cat /tmp/recv_err.txt"))
    net.stop()


if __name__ == "__main__":
    main()
