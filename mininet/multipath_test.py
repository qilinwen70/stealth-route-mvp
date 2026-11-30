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
        s1 = self.addSwitch("s1")
        s2 = self.addSwitch("s2")
        self.addLink(h1, s1)
        self.addLink(h2, s2)
        for i in range(4):
            m = self.addSwitch("m%d" % (i + 1))
            self.addLink(s1, m)
            self.addLink(m, s2)


def main():
    topo = FourPathTopo()
    ctrl = lambda name: RemoteController(name, ip="127.0.0.1", port=6653)
    net = Mininet(topo=topo, controller=ctrl, autoSetMacs=True)
    net.start()
    h1 = net.get("h1")
    h2 = net.get("h2")

    h2.cmd(
        'python2 -c "import socket;'
        's=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);'
        's.bind((\"0.0.0.0\",9999));s.settimeout(8);'
        'exec(\"for _ in range(4):\\n d,a=s.recvfrom(2000)\\n print(a[1],len(d))\")"'
        " > /tmp/h2_recv.txt 2>&1 &"
    )
    time.sleep(0.5)

    h1.cmd(
        'python2 -c "import socket,time;'
        'exec(\"for p in [20001,20002,20003,20004]:\\n'
        ' s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\\n'
        ' s.bind((\\\"\\\",p))\\n'
        ' s.sendto(b\\\"x\\\"*1000,(\\\"10.0.0.2\\\",9999))\\n'
        ' time.sleep(0.2)\")"'
    )
    time.sleep(1.5)

    print("=== h2 received (src_port, length) ===")
    print(h2.cmd("cat /tmp/h2_recv.txt"))
    print("=== s1 UDP flows ===")
    print(net.get("s1").cmd("ovs-ofctl -O OpenFlow13 dump-flows s1 | grep udp_src"))
    net.stop()


if __name__ == "__main__":
    main()
