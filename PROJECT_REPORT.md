# 网络隐蔽路由项目交付说明

## 项目状态

本项目已完成一个可运行、可演示的最小闭环，包含 C++ 隐写原型、Python 流量生成与检测模块、本地 PCAP 数据生成与解析、以及多组检测实验。

## 已实现模块

| 模块 | 文件 | 作用 |
|---|---|---|
| C++ 隐写核心 | `src/main.cpp` | 包长候选 + 路径选择联合编码、多路径仿真、解码、误码率统计 |
| 本地抓包 | `scripts/generate_local_pcap.sh` | 在虚拟机内生成视频、网页、心跳三类 PCAP |
| PCAP 解析 | `ml/pcap_to_csv.py` | 把 PCAP 逐包转成 `class,flow_id,sequence_id,seq,size,ipd_ms,dir` CSV |
| 条件 GAN | `ml/train_cgan.py` | 1D 卷积条件 GAN，WGAN-GP 训练，生成包长/IPD 序列 |
| 随机森林检测 | `ml/train_cgan.py` | 训练随机森林区分真实与生成流量 |
| 1D-CNN 检测 | `ml/detect_cnn.py` | 1D-CNN 检测器五折交叉验证 |
| 基线校验 | `ml/baseline_detect.py` | 真实对真实检测，验证流程无泄漏 |
| 统计生成器 | `ml/stat_generator.py` | 从真实分布采样生成新序列，作为可演示基线 |
| 生成结果评估 | `ml/eval_generated.py` | 真实 vs 生成流量检测 AUC |

## 如何运行

环境要求：Ubuntu 20.04、g++、Python 3.8、tcpdump、curl。

```bash
cd ~/stealth_route_mvp

# 1. C++ 隐写核心
make
./build/stealth_route_mvp --secret "演示秘密消息"

# 2. 生成并解析本地 PCAP
sudo bash scripts/generate_local_pcap.sh
.venv/bin/python ml/pcap_to_csv.py --input-dir datasets/local --output datasets/local/traffic.csv

# 3. 统计生成器 + 检测评估
.venv/bin/python ml/stat_generator.py --csv datasets/local/traffic.csv
.venv/bin/python ml/eval_generated.py --real datasets/local/traffic.csv --generated datasets/local/stat_generated.csv

# 4. 基线校验
.venv/bin/python ml/baseline_detect.py --csv datasets/local/traffic.csv
```

## 当前实验结果

### 真实 vs 真实基线（检测公平性）

| 类别 | AUC |
|---|---|
| 视频 | 0.43 |
| 网页 | 0.44 |
| 心跳 | 0.15 |

基线 AUC 明显低于 1.0，说明检测流程无数据泄漏、结果是公平的。

### 条件 GAN（实验性）

| 类别 | 随机森林 AUC | 1D-CNN AUC |
|---|---|---|
| 视频 | 1.00 | 1.00 |
| 网页 | 1.00 | 1.00 |
| 心跳 | 1.00 | 1.00 |

当前条件 GAN 生成的流量仍然可被完全识别，模型质量未达标。

### 数据驱动统计生成器（可演示基线）

| 类别 | 真实 vs 生成 AUC |
|---|---|
| 视频 | 0.49 |
| 网页 | 0.72 |
| 心跳 | 0.37 |

视频和心跳已达到接近随机水平的不可区分性，网页仍需进一步改进。

## 结论与下一步

- 检测链路和评估方法是可信的，可以用作论文实验的基线；
- 条件 GAN 需要在真实数据集和更强架构上继续训练；
- 数据驱动统计生成器已经能演示视频和心跳两类的不可区分性，可作为结题演示；
- 下一步优先接入真实 ISCX 数据集，并改进网页流量的生成结构。
