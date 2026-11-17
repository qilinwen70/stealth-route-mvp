# 生成式伪装与攻击检测模块（Python）

这一步在 C++ MVP 的基础上，把“高斯统计模板”替换为条件 GAN，并用随机森林作为
攻击检测器评估生成流量的统计不可区分性。

## 运行

```bash
cd ~/stealth_route_mvp
.venv/bin/python ml/train_cgan.py --epochs 40 --samples 2000
```

主要输出：

- `models/cgan_generator.pt`：训练好的生成器权重；
- `results/gan_report.json`：每类流量的检测器 AUC 与分布距离。

`detector_auc` 越接近 0.5，说明攻击检测器越难把生成流量与真实流量分开。

## 后续接入

- 把 `--csv` 参数接上真实 PCAP 特征文件，替换合成数据；
- 把生成器的输出接到 C++ 发送端的候选集隐写编码；
- 将随机森林替换为 1D-CNN 序列检测器。
