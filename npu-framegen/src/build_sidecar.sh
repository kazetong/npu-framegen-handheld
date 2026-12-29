#!/bin/bash
# framegen sidecar + 测试客户端构建
set -e
cd "$(dirname "$0")"
NPU_FG=/var/home/armada/npu-fg

g++ -O2 -std=c++17 -pthread framegen_sidecar.cpp -ldl -I$NPU_FG/inc247/QNN -o framegen_sidecar
g++ -O2 -std=c++17 npu_lat.cpp -ldl -I$NPU_FG/inc247/QNN -o npu_lat
g++ -O2 -std=c++17 fg_client.cpp -o fg_client

echo "built: framegen_sidecar npu_lat fg_client"
