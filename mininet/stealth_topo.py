# -*- coding: utf-8 -*-
#!/usr/bin/env python2
"""四路径 Mininet 拓扑，用于多路径转发连通性验证。"""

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


if __name__ == "__main__":
    topo = FourPathTopo()
    ctrl = lambda name: RemoteController(name, ip="127.0.0.1", port=6653)
    net = Mininet(topo=topo, controller=ctrl, autoSetMacs=True)
    net.start()
    print("四路径拓扑已启动")
    net.pingAll()
    net.stop()
