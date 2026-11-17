#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${EUID}" -ne 0 ]]; then
  echo "请用 sudo 运行: sudo bash scripts/generate_local_pcap.sh"
  exit 1
fi

for tool in tcpdump python3 curl dd; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "缺少工具: $tool"
    exit 1
  fi
done

OUT="datasets/local"
mkdir -p "$OUT"

echo "[1/3] 生成 video.pcap ..."
timeout 20 tcpdump -i lo -s 0 -w "$OUT/video.pcap" 'udp portrange 19000-19019' &
CAP_PID=$!
sleep 1
python3 - <<'PY'
import random
import socket
import time

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rng = random.Random(20241119)
for _ in range(200):
    for i in range(40):
        size = max(200, min(1400, int(rng.gauss(1050, 180))))
        sock.sendto(b"V" * size, ("127.0.0.1", 19000 + i))
    time.sleep(0.008)
PY
wait "$CAP_PID" || true

echo "[2/3] 生成 web.pcap ..."
mkdir -p /tmp/stealth_web_data
dd if=/dev/urandom of=/tmp/stealth_web_data/blob.bin bs=1M count=5 status=none
python3 -m http.server 18080 --bind 127.0.0.1 --directory /tmp/stealth_web_data \
  >/tmp/stealth_http.log 2>&1 &
HTTP_PID=$!
sleep 1
timeout 20 tcpdump -i lo -s 0 -w "$OUT/web.pcap" 'tcp port 18080' &
CAP_PID=$!
sleep 1
for _ in $(seq 1 30); do
  curl -s http://127.0.0.1:18080/blob.bin -o /dev/null
done
wait "$CAP_PID" || true
kill "$HTTP_PID" >/dev/null 2>&1 || true

echo "[3/3] 生成 heartbeat.pcap ..."
timeout 20 tcpdump -i lo -s 0 -w "$OUT/heartbeat.pcap" 'udp portrange 19020-19059' &
CAP_PID=$!
sleep 1
python3 - <<'PY'
import socket
import time

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for _ in range(200):
    for i in range(40):
        sock.sendto(b"H" * 120, ("127.0.0.1", 19020 + i))
    time.sleep(0.05)
PY
wait "$CAP_PID" || true

echo "完成，输出目录: $OUT"
ls -lh "$OUT"/*.pcap
