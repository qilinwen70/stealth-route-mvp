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

    h2.popen("python2", "/home/wql/stealth_route_mvp/mininet/h2_recv.py")
    time.sleep(0.5)

    h1.cmd("python2 /home/wql/stealth_route_mvp/mininet/h1_send.py")
    time.sleep(1.5)

    print("=== h2 received (src_port, length) ===")
    print(h2.cmd("cat /tmp/h2_recv.txt"))
    print("=== s1 flows ===")
    print(net.get("s1").cmd("ovs-ofctl -O OpenFlow13 dump-flows s1"))
    print("=== m2 flows ===")
    print(net.get("m2").cmd("ovs-ofctl -O OpenFlow13 dump-flows m2"))
    net.stop()


if __name__ == "__main__":
    main()
