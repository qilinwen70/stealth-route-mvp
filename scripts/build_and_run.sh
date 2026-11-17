#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p build
g++ -std=c++17 -O2 -Wall -Wextra src/main.cpp -o build/stealth_route_mvp

./build/stealth_route_mvp "${@:-}"
