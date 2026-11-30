# 生成式流量伪装与多路径隐写路由

本项目研究“基于生成式流量伪装与隐写嵌入的动态隐蔽路由”。目标是让发送端生成的流量在统计特征上与真实目标流量不可区分，同时通过包长、路径等隐写通道承载秘密信息。

当前项目已经形成完整实验闭环：数据、生成、检测、评估、C++ 隐写核心、Mininet/Ryu 多路径环境都已搭好。

## 项目结构

```text
src/                    C++ 隐写核心
ml/                     Python 流量生成、检测与评估
mininet/                Mininet + Ryu 多路径环境
scripts/                本地抓包与构建脚本
datasets/               数据（未提交到 Git）
models/                 训练模型权重（未提交）
results/                实验结果与图表（未提交）
PROJECT_REPORT.md       阶段性报告
```

## 核心组件

### C++ 隐写核心

`src/main.cpp` 实现包长候选 + 路径选择联合编码，每包承载 4 bit，含多路径仿真、解码和误码率统计。

```bash
make
./build/stealth_route_mvp --secret "演示秘密消息" --seed 12345
```

支持读取外部生成器产出的流量计划：

```bash
./build/stealth_route_mvp --plan datasets/ipd_markov_generated.csv --secret "integration test"
```

### Python 流量生成与检测

- `ml/pcap_to_csv.py`：PCAP 转逐包序列 CSV；
- `ml/train_cgan.py`：条件 GAN；
- `ml/ar_generator.py`、`ar_gen2.py`、`ar_gen3.py`：自回归生成器；
- `ml/ipd_hier.py`、`ipd_twostate.py`、`ipd_burst.py`、`ipd_markov.py`：IPD 建模；
- `ml/fair_eval.py`、`recalibrate_eval.py`：公平基线与水 Wasserstein z 分数评估；
- `ml/detect_cnn.py`：1D-CNN 检测器；
- `ml/make_plots.py`：可视化结果图。

### Mininet / Ryu 多路径

- `mininet/stealth_topo.py`：四路径拓扑；
- `mininet/stealth_controller.py`：Ryu 控制器；
- `mininet/multipath_test.py`：UDP 四路径分流测试；
- `mininet/stego_test.py`：包长 + 路径隐写端到端传输；
- 已安装 Mininet 2.2.2、Open vSwitch 2.13、Ryu 4.30。

运行方式：

```bash
cd ~/stealth_route_mvp/mininet
ryu-manager stealth_controller.py
```

另开终端：

```bash
cd ~/stealth_route_mvp/mininet
sudo python2 stealth_topo.py       # 四路径连通性
sudo python2 multipath_test.py     # UDP 四条路径分流
sudo python2 stego_test.py         # 包长 + 路径隐写，解码 HELLO
```

## 数据

真实数据来自 ISCX VPN-nonVPN 2016，选取三类：

```text
video       612 条序列
web         669 条序列
heartbeat   1335 条序列
```

每条序列 50 个包，特征为包长、IPD、方向。

## 实验结果摘要

公平基线显示检测流程无数据泄漏，真实 vs 真实 AUC 约 0.5。

多个生成模型在真实数据上仍无法通过检测：条件 GAN 和自回归模型 AUC 接近 1.0，校准后的 IPD z 分数仍在 5 到 22 之间。包长已经基本匹配，方向大部分匹配，IPD 的重尾与突发空闲结构是当前主要瓶颈。

详细结果见 [PROJECT_REPORT.md](PROJECT_REPORT.md)。

## 当前状态

- 数据链路、检测器、公平评估已完成；
- C++ 隐写核心已完成并支持外部流量计划；
- 条件 GAN、自回归生成器、IPD 层次模型已实现但效果不足；
- Mininet/Ryu 四路径拓扑已连通，环路已用静态生成树消除；
- UDP 多路径分流已验证，源端口 20001 到 20004 分别走 m1 到 m4；
- 包长 + 路径隐写已在 Mininet 上完成端到端传输，成功解码秘密消息；
- Mininet 演示已使用生成器产出的真实包长计划，并对消息做 AES-GCM 加密；
- 可视化图表已生成，位于 `results/figures/`。

## 下一步

1. 在 Mininet 多路径上跑真实的包长 + 路径隐写收发；
2. 继续改进 IPD 重尾建模，把 z 分数压到 2 以内；
3. 把生成器输出接入 C++ 隐写发送端；
4. 加入 AES-GCM 加密；
5. 整理论文实验章节和专利交底书。
