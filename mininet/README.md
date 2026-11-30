# Mininet / Ryu 多路径环境

已安装：

- Mininet 2.2.2
- Open vSwitch 2.13
- Ryu 4.30（系统 python3）

## 运行

```bash
cd ~/stealth_route_mvp/mininet

# 启动 Ryu 控制器
ryu-manager stealth_controller.py

# 另开终端启动四路径拓扑（Mininet Python 模块是 python2）
sudo python2 stealth_topo.py
```

拓扑为 h1 - s1 - m1..m4 - s2 - h2，共四条并行的交换机路径。

注意：`stealth_controller.py` 目前是二层学习交换机，用于连通性验证；下一步可改为按 UDP 源端口选择路径的多路径控制器。
