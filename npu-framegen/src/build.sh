#!/bin/bash
# IFRNet 合成阶段构建脚本
set -e
cd "$(dirname "$0")"
NPU_FG=/var/home/armada/npu-fg

# 1. 着色器（glslang 从 guestos 拷贝，本机 /usr 只读）
./glslang -V --target-env vulkan1.1 warp_fuse_ssbo.comp -o warp_fuse_ssbo.spv

# 2. 离线合成验证
g++ -O2 -std=c++17 vk_fuse.cpp -lvulkan -o vk_fuse

# 3. 端到端（NPU + GPU）
g++ -O2 -std=c++17 e2e_fuse.cpp -o e2e_fuse -lvulkan -ldl -I$NPU_FG/inc247/QNN

echo "built: warp_fuse_ssbo.spv vk_fuse e2e_fuse"
