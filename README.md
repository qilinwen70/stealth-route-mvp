# 生成式流量伪装与多路径隐写路由

本项目研究“基于生成式流量伪装与隐写嵌入的动态隐蔽路由”。目标是让发送端生成的流量在统计特征上与真实目标流量不可区分，同时通过包长和路径选择等隐写通道承载秘密信息。

当前项目已经形成完整闭环：数据、生成、检测、评估、C++ 隐写核心、Mininet/Ryu 多路径、Qt 前端都已具备，端到端演示可运行。

## 项目结构

```text
src/                    C++ 隐写核心
ml/                     Python 流量生成、检测与评估
mininet/                Mininet + Ryu 四路径环境
qt_app/                 PyQt5 桌面前端
scripts/                本地抓包与构建脚本
datasets/               数据（未提交到 Git）
models/                 训练模型权重（未提交）
results/                实验结果与图表（未提交）
PROJECT_REPORT.md       阶段性实验报告
PROJECT_OVERVIEW.md     面向导师的项目总体说明
```

## 核心能力

### C++ 隐写核心

`src/main.cpp` 实现包长候选 + 路径选择联合编码，每包承载 4 bit，含多路径仿真、解码和误码率统计，并支持读取外部生成器产出的流量计划。

```bash
make
./build/stealth_route_mvp --secret "hello" --seed 12345
./build/stealth_route_mvp --plan datasets/ipd_markov_generated.csv --secret "hello"
```

### 流量生成与检测

`ml/` 下包含条件 GAN、自回归 WaveNet、对数分箱生成器、多种 IPD 模型、随机森林和 1D-CNN 检测器，以及公平基线和 Wasserstein z 分数评估。

```bash
cd ~/stealth_route_mvp
.venv/bin/python ml/train_cgan.py --csv datasets/real_traffic.csv
.venv/bin/python ml/recalibrate_eval.py --real datasets/real_traffic.csv --generated datasets/ipd_markov_generated.csv
.venv/bin/python ml/make_plots.py
```

### Mininet / Ryu 四路径

四路径拓扑已连通，UDP 源端口 20001 到 20004 分别映射到四条路径，并完成包长 + 路径 + AES-GCM 的端到端隐写演示。

```bash
cd ~/stealth_route_mvp/mininet
ryu-manager stealth_controller.py
sudo python2 stealth_topo.py
sudo python2 multipath_test.py
sudo python2 stego_test.py
```

### Qt 桌面前端

```bash
cd ~/stealth_route_mvp
python3 qt_app/main.py
```

## 当前状态

- C++ 隐写核心完成，支持外部流量计划；
- 真实 ISCX 数据链路完成；
- 生成模型已实现多套，但 IPD 重尾匹配尚未达标；
- 检测与公平评估完成；
- Mininet/Ryu 四路径和端到端隐写演示完成；
- Qt 桌面前端完成，待实机验证全部按钮。

详细进度、实验结果、不足与改进方向见 [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)。
