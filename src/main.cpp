#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace stealth {

// ---------------------------------------------------------------------------
// 确定性伪随机数：xorshift64*，保证实验可复现
// ---------------------------------------------------------------------------
struct Rng {
    std::uint64_t state;

    explicit Rng(std::uint64_t seed) {
        state = seed == 0 ? 0x9E3779B97F4A7C15ULL : seed;
    }

    std::uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1DULL;
    }

    double uniform01() {
        // 53 位精度，位于 [0, 1)
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }

    double gaussian() {
        double u1 = std::max(uniform01(), 1e-12);
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }

    std::size_t range(std::size_t n) {
        return static_cast<std::size_t>(next() % n);
    }
};

// ---------------------------------------------------------------------------
// 流量模板：MVP 阶段用“高斯统计模板”代替 GAN。
// 后续替换点 1：把 TrafficTemplate 换成生成模型的输出接口。
// ---------------------------------------------------------------------------
struct TrafficTemplate {
    const char* name;
    double sizeMean;
    double sizeStd;
    double ipdMeanMs;
    double ipdStdMs;
    double upFraction;  // 上行包占比
};

const std::array<TrafficTemplate, 3> kTrafficClasses = {{
    {"video", 1050.0, 180.0, 8.0, 2.5, 0.72},
    {"web", 520.0, 220.0, 24.0, 9.0, 0.55},
    {"heartbeat", 90.0, 18.0, 900.0, 120.0, 0.50},
}};

struct Packet {
    int seq;      // 实验用序号，便于解码器对齐
    int size;     // 字节
    double ipdMs; // 与前一个包的发送间隔
    int dir;      // +1 上行，-1 下行
    int path;     // 0..3
};

struct PathState {
    double latencyMs;
    double lossRate;
};

struct ThreatProfile {
    const char* name;
    int spacing;          // 包长候选的间距，越大越随机，也越容易被察觉
    double baseLatencyMs; // 每跳基础时延
    double lossRate;      // 每路径丢包率
};

std::array<PathState, 4> makePaths(const ThreatProfile& threat) {
    std::array<PathState, 4> paths{};
    for (std::size_t i = 0; i < paths.size(); ++i) {
        paths[i].latencyMs = threat.baseLatencyMs * static_cast<double>(i + 1);
        paths[i].lossRate = threat.lossRate * static_cast<double>(i + 1) * 0.5;
    }
    return paths;
}

const std::array<ThreatProfile, 3> kThreats = {{
    {"low", 8, 2.0, 0.005},
    {"mid", 16, 4.0, 0.02},
    {"high", 28, 7.0, 0.06},
}};

// ---------------------------------------------------------------------------
// 模板序列生成（对应 MVP 流程图里的“目标流量模板生成”）
// ---------------------------------------------------------------------------
std::vector<Packet> generateTemplateSequence(Rng& rng,
                                             const TrafficTemplate& tpl,
                                             std::size_t count) {
    std::vector<Packet> seq;
    seq.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        Packet p;
        p.seq = static_cast<int>(i);
        double size = tpl.sizeMean + tpl.sizeStd * rng.gaussian();
        p.size = static_cast<int>(std::lround(std::clamp(size, 40.0, 1460.0)));
        double ipd = tpl.ipdMeanMs + tpl.ipdStdMs * rng.gaussian();
        p.ipdMs = std::max(0.5, ipd);
        p.dir = rng.uniform01() < tpl.upFraction ? 1 : -1;
        p.path = 0;
        seq.push_back(p);
    }
    return seq;
}

std::vector<Packet> readPlanCsv(const std::string& path) {
    std::ifstream in(path);
    std::vector<Packet> plan;
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (header) {
            header = false;
            continue;
        }
        std::stringstream ss(line);
        std::string field;
        std::vector<std::string> cols;
        while (std::getline(ss, field, ',')) {
            cols.push_back(field);
        }
        if (cols.size() < 7) {
            continue;
        }
        Packet p;
        p.seq = std::stoi(cols[3]);
        p.size = std::stoi(cols[4]);
        p.ipdMs = std::stod(cols[5]);
        p.dir = std::stoi(cols[6]);
        p.path = 0;
        plan.push_back(p);
    }
    return plan;
}

// ---------------------------------------------------------------------------
// 包长候选集：围绕模板基础包长取对称的 4 个合法长度。
// 对称设计保证嵌入 2 bit 包长信息后，均值基本不漂移。
// ---------------------------------------------------------------------------
std::array<int, 4> sizeCandidates(double baseSize, int spacing) {
    int b = static_cast<int>(std::lround(baseSize));
    std::array<int, 4> cand = {{
        b - 3 * spacing,
        b - spacing,
        b + spacing,
        b + 3 * spacing,
    }};
    for (int& v : cand) {
        v = std::clamp(v, 40, 1460);
    }
    std::sort(cand.begin(), cand.end());
    for (std::size_t i = 1; i < cand.size(); ++i) {
        if (cand[i] <= cand[i - 1]) {
            cand[i] = cand[i - 1] + 1;
        }
    }
    return cand;
}

int indexOfCandidate(int size, const std::array<int, 4>& cand) {
    int best = 0;
    int bestDist = std::abs(size - cand[0]);
    for (int i = 1; i < 4; ++i) {
        int d = std::abs(size - cand[i]);
        if (d < bestDist) {
            bestDist = d;
            best = i;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// 密钥控制下的按包旋转：让候选下标与路径标签的映射不被固定。
// 接收端用同样的 seed 还原。后续替换点 2：换成更严格的信息论编码。
// ---------------------------------------------------------------------------
int rotationForPacket(std::uint64_t seed, std::size_t packetIndex) {
    Rng k(seed ^ ((packetIndex + 1) * 0x9E3779B97F4A7C15ULL));
    return static_cast<int>(k.range(4));
}

std::vector<int> bytesToBits(const std::string& bytes) {
    std::vector<int> bits;
    bits.reserve(bytes.size() * 8);
    for (unsigned char c : bytes) {
        for (int b = 0; b < 8; ++b) {
            bits.push_back((c >> b) & 1);
        }
    }
    return bits;
}

std::string bitsToBytes(const std::vector<int>& bits) {
    std::string out;
    out.reserve((bits.size() + 7) / 8);
    for (std::size_t base = 0; base < bits.size(); base += 8) {
        unsigned char c = 0;
        for (int b = 0; b < 8; ++b) {
            std::size_t idx = base + b;
            if (idx < bits.size() && bits[idx]) {
                c |= static_cast<unsigned char>(1u << b);
            }
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

// 把任意字符串变成可打印显示
std::string printable(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        if (c >= 32 && c < 127) {
            oss << static_cast<char>(c);
        } else {
            oss << '.';
        }
    }
    return oss.str();
}

// ---------------------------------------------------------------------------
// 编码：每包承载 4 bit（包长 2 bit + 路径 2 bit）
// ---------------------------------------------------------------------------
struct EncodedRun {
    std::vector<Packet> plan;
    std::vector<int> secretBits;
    std::size_t packetCount;
};

EncodedRun encode(const std::string& secret,
                  const ThreatProfile& threat,
                  std::uint64_t seed,
                  const std::vector<Packet>& baseSeq) {
    // 先放 16 bit 长度头，再接数据，最后补零到 4 的倍数
    std::vector<int> payload = bytesToBits(secret);
    std::size_t len = secret.size();
    std::vector<int> bits;
    for (int b = 0; b < 16; ++b) {
        bits.push_back((static_cast<int>(len) >> b) & 1);
    }
    bits.insert(bits.end(), payload.begin(), payload.end());
    while (bits.size() % 4 != 0) {
        bits.push_back(0);
    }

    const std::size_t totalPackets = bits.size() / 4;
    std::vector<Packet> plan;
    plan.reserve(totalPackets);
    for (std::size_t i = 0; i < totalPackets; ++i) {
        Packet p = baseSeq[i % baseSeq.size()];
        auto cand = sizeCandidates(p.size, threat.spacing);
        int rot = rotationForPacket(seed, i);

        int sizeBits = 0;
        int pathBits = 0;
        for (int k = 0; k < 2; ++k) {
            sizeBits |= bits[i * 4 + k] << k;
            pathBits |= bits[i * 4 + 2 + k] << k;
        }

        p.size = cand[(sizeBits + rot) % 4];
        p.path = (pathBits + rot) % 4;
        plan.push_back(p);
    }

    return {plan, bits, totalPackets};
}

// ---------------------------------------------------------------------------
// 仿真传输：按路径时延和丢包率决定是否到达
// ---------------------------------------------------------------------------
struct TransportResult {
    std::vector<Packet> received;
    double totalLatencyMs;
    std::size_t dropped;
};

TransportResult transmit(const std::vector<Packet>& plan,
                         const std::array<PathState, 4>& paths,
                         std::uint64_t seed) {
    Rng rng(seed + 1);
    TransportResult result;
    result.dropped = 0;
    result.totalLatencyMs = 0.0;
    result.received.reserve(plan.size());

    for (const Packet& p : plan) {
        const PathState& path = paths[static_cast<std::size_t>(p.path)];
        if (rng.uniform01() < path.lossRate) {
            ++result.dropped;
            continue;
        }
        result.received.push_back(p);
        result.totalLatencyMs += path.latencyMs;
    }
    return result;
}

// ---------------------------------------------------------------------------
// 解码：用同样的 seed 还原 4 bit，并统计误码率
// ---------------------------------------------------------------------------
struct DecodeResult {
    std::string message;
    std::vector<int> decodedBits;
    std::size_t correctBits;
    std::size_t totalBits;
    double ber;
};

DecodeResult decode(const EncodedRun& run,
                    const ThreatProfile& threat,
                    const TransportResult& transport,
                    std::uint64_t seed,
                    const std::vector<Packet>& baseSeq) {
    const std::size_t totalPacked = run.packetCount * 4;
    std::vector<int> decodedBits(totalPacked, -1);

    for (const Packet& p : transport.received) {
        std::size_t i = static_cast<std::size_t>(p.seq);
        if (i >= run.packetCount) {
            continue;
        }
        int rot = rotationForPacket(seed, i);
        auto cand = sizeCandidates(baseSeq[i].size, threat.spacing);
        int sizeIdx = indexOfCandidate(p.size, cand);
        int sizeBits = (sizeIdx - rot + 4) % 4;
        int pathBits = (p.path - rot + 4) % 4;

        decodedBits[i * 4 + 0] = (sizeBits >> 0) & 1;
        decodedBits[i * 4 + 1] = (sizeBits >> 1) & 1;
        decodedBits[i * 4 + 2] = (pathBits >> 0) & 1;
        decodedBits[i * 4 + 3] = (pathBits >> 1) & 1;
    }

    DecodeResult result;
    result.decodedBits = decodedBits;
    result.totalBits = run.secretBits.size();
    result.correctBits = 0;
    for (std::size_t i = 0; i < result.totalBits; ++i) {
        if (decodedBits[i] == run.secretBits[i]) {
            ++result.correctBits;
        }
    }
    result.ber = result.totalBits == 0
                     ? 0.0
                     : 1.0 - static_cast<double>(result.correctBits) /
                                 static_cast<double>(result.totalBits);

    // 从解码 bits 还原消息（只取长度头表示的部分）
    if (result.totalBits >= 16) {
        int msgLen = 0;
        for (int b = 0; b < 16; ++b) {
            if (decodedBits[static_cast<std::size_t>(b)] == 1) {
                msgLen |= (1 << b);
            }
        }
        std::vector<int> msgBits;
        for (int b = 0; b < msgLen * 8 && (16 + b) < static_cast<int>(decodedBits.size()); ++b) {
            int v = decodedBits[static_cast<std::size_t>(16 + b)];
            msgBits.push_back(v == 1 ? 1 : 0);
        }
        result.message = bitsToBytes(msgBits);
    } else {
        result.message.clear();
    }
    return result;
}

// ---------------------------------------------------------------------------
// 简单统计评估：MVP 不训练真实分类器，只报告可检测性代理指标
// ---------------------------------------------------------------------------
template <typename T>
double mean(const std::vector<T>& values) {
    if (values.empty()) {
        return 0.0;
    }
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

double stddev(const std::vector<int>& values, double m) {
    if (values.size() < 2) {
        return 0.0;
    }
    double acc = 0.0;
    for (int v : values) {
        double d = static_cast<double>(v) - m;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(values.size() - 1));
}

void printStats(const std::vector<Packet>& normalPlan,
                const std::vector<Packet>& stegoPlan) {
    std::vector<int> normalSize, stegoSize;
    std::vector<double> normalIpd, stegoIpd;
    for (const auto& p : normalPlan) {
        normalSize.push_back(p.size);
        normalIpd.push_back(p.ipdMs);
    }
    for (const auto& p : stegoPlan) {
        stegoSize.push_back(p.size);
        stegoIpd.push_back(p.ipdMs);
    }

    double nm = mean(normalSize);
    double sm = mean(stegoSize);
    double nsd = stddev(normalSize, nm);
    double ssd = stddev(stegoSize, sm);
    double nipd = mean(normalIpd);
    double sipd = mean(stegoIpd);

    double sizeDist = nsd > 0.0
                          ? 0.5 * std::abs(sm - nm) / nsd +
                                0.5 * std::abs(ssd - nsd) / nsd
                          : 0.0;
    double ipdDist = nipd > 0.0 ? std::abs(sipd - nipd) / nipd : 0.0;
    double detectability = 0.5 * sizeDist + 0.5 * ipdDist;

    std::cout << "  包长均值/标准差: 模板 " << std::fixed << std::setprecision(1)
              << nm << "/" << nsd << " | 伪装后 " << sm << "/" << ssd << "\n";
    std::cout << "  IPD 均值(ms): 模板 " << nipd << " | 伪装后 " << sipd << "\n";
    std::cout << std::setprecision(4);
    std::cout << "  归一化分布距离(包长): " << sizeDist << "\n";
    std::cout << "  归一化分布距离(IPD): " << ipdDist << "\n";
    std::cout << "  可检测性指标(越小越像): " << detectability << "\n";
}

}  // namespace stealth

int main(int argc, char** argv) {
    using namespace stealth;

    std::string secret = "Hello StealthRoute MVP";
    std::uint64_t seed = 20241119ULL;
    std::string planPath;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--secret" && i + 1 < argc) {
            secret = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--plan" && i + 1 < argc) {
            planPath = argv[++i];
        }
    }

    std::vector<Packet> planPool;
    if (!planPath.empty()) {
        planPool = readPlanCsv(planPath);
        std::cout << "读取外部流量计划: " << planPath
                  << " (" << planPool.size() << " 包)\n";
    }

    std::cout << "==============================================================\n";
    std::cout << "生成式流量伪装与多路径隐写 MVP (C++17)\n";
    std::cout << "==============================================================\n";
    std::cout << "秘密消息: " << printable(secret) << "\n";
    std::cout << "随机种子: " << seed << "\n\n";

    for (const auto& tpl : kTrafficClasses) {
        for (const auto& threat : kThreats) {
            std::cout << "== 流量模板: " << tpl.name
                      << " | 威胁等级: " << threat.name << " ==\n";

            const std::size_t secretBits = 16 + secret.size() * 8;
            const std::size_t packetCount = (secretBits + 3) / 4;
            std::vector<Packet> baseSeq;
            if (!planPool.empty()) {
                baseSeq = planPool;
            } else {
                Rng rng(seed);
                baseSeq = generateTemplateSequence(rng, tpl, packetCount);
            }

            EncodedRun run = encode(secret, threat, seed, baseSeq);

            // 生成一份“不嵌入信息”的对照序列，用于统计距离评估
            std::vector<Packet> plain(baseSeq.begin(),
                                      baseSeq.begin() +
                                          static_cast<std::ptrdiff_t>(
                                              std::min<std::size_t>(packetCount, baseSeq.size())));

            auto paths = makePaths(threat);
            TransportResult transport = transmit(run.plan, paths, seed);
            DecodeResult decoded = decode(run, threat, transport, seed, baseSeq);

            double capacity = run.packetCount == 0
                                  ? 0.0
                                  : static_cast<double>(run.secretBits.size()) /
                                        static_cast<double>(run.packetCount);

            std::cout << "  秘密数据: " << secret.size() << " 字节, "
                      << run.secretBits.size() << " bit\n";
            std::cout << "  使用数据包: " << run.packetCount
                      << ", 隐写容量: " << capacity << " bit/pkt\n";
            std::cout << "  发送/接收/丢失: " << run.plan.size() << "/"
                      << transport.received.size() << "/"
                      << transport.dropped << "\n";
            std::cout << "  解码正确 bit: " << decoded.correctBits << "/"
                      << decoded.totalBits << ", 误码率: " << std::fixed
                      << std::setprecision(4) << decoded.ber << "\n";
            std::cout << "  解码消息: " << printable(decoded.message) << "\n";
            std::cout << "  平均端到端时延: " << (transport.received.empty()
                                                     ? 0.0
                                                     : transport.totalLatencyMs /
                                                           static_cast<double>(
                                                               transport.received.size()))
                      << " ms\n";
            printStats(plain, run.plan);
            std::cout << "\n";
        }
    }

    std::cout << "MVP 演示完成。下一步替换点:\n";
    std::cout << "  1) generateTemplateSequence -> 条件 GAN 生成器\n";
    std::cout << "  2) rotationForPacket 的映射 -> 分布约束候选编码\n";
    std::cout << "  3) 可检测性指标 -> 随机森林/1D-CNN 攻击检测器\n";
    return 0;
}
