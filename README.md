# 生成式流量伪装与多路径隐写 MVP（C++17）

这是一个最小可运行原型，用标准 C++17 实现整条演示链路：

```text
秘密消息
  -> 转成比特流
  -> 按目标流量模板生成合法包长
  -> 在包长候选(2 bit) + 路径选择(2 bit) 中嵌入秘密
  -> 多路径仿真传输(含时延/丢包)
  -> 接收端按共享种子解码
  -> 统计伪装质量与误码率
```

MVP 阶段用“高斯统计模板”代替 GAN，代码中已经标出三个后续替换点：

1. `generateTemplateSequence` 换成条件 GAN 生成器；
2. `rotationForPacket` 的映射换成分布约束候选编码；
3. 可检测性代理指标换成随机森林 / 1D-CNN 攻击检测器。

## 编译

Ubuntu 20.04 需要先安装编译器（CMake 可选）：

```bash
sudo apt-get update
sudo apt-get install -y g++ make cmake
```

使用 Make：

```bash
make
./build/stealth_route_mvp
```

使用 CMake：

```bash
cmake -S . -B build-cmake
cmake --build build-cmake -j
./build-cmake/stealth_route_mvp
```

## 运行参数

```bash
./build/stealth_route_mvp --secret "你的秘密消息" --seed 12345
```

## 输出解释

- `隐写容量 bit/pkt`：每个数据包承载的秘密比特数，MVP 固定为 4；
- `误码率`：秘密比特解码错误的占比，由丢包造成；
- `归一化分布距离`：伪装后包长、IPD 与模板的差异，越小越好；
- `可检测性指标`：0 到 1 之间的代理指标，后续会被真实分类器替换。

## 下一步

1. 接入真实 PCAP 流量，替换高斯模板；
2. 实现轻量 cGAN + 1D-CNN 序列生成；
3. 加入 AES-GCM 加密；
4. 把多路径仿真接到 Mininet/Ryu；
5. 用随机森林和 1D-CNN 做攻击检测实验。
