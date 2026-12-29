#!/bin/bash
# 恢复的构建脚本（持久化于 npu-fg/src/build/）
set -eu
S=/var/home/armada/npu-fg/src
OUT="$S/build"
VKROOTS=/var/home/armada/build/vkroots
QNNINC=/var/home/armada/npu-fg/inc247/QNN
mkdir -p "$OUT"

MODE="${1:-all}"

build_layer() {
  local src="$1" out="$2"
  echo "== build layer: $(basename "$src")"
  g++ -O2 -fPIC -shared -std=c++20 \
      -I "$VKROOTS" \
      "$src" \
      -o "$out"
  echo "   -> $(stat -c %s "$out") bytes"
}

build_sidecar() {
  local src="$1" out="$2"
  echo "== build sidecar: $(basename "$src")"
  g++ -O2 -std=c++20 -pthread \
      -I "$S/sidecar" -I "$QNNINC" \
      "$src" "$S/sidecar/fuse2.cpp" \
      -lvulkan -ldl \
      -o "$out"
  echo "   -> $(stat -c %s "$out") bytes"
}

case "$MODE" in
  layer)   build_layer "$S/layer/VkLayer_framegen.ancestor-Dec01.cpp" "$OUT/libVkLayer_framegen.test.so" ;;
  sidecar) build_sidecar "$S/sidecar/framegen_sidecar.ancestor-Dec01.cpp" "$OUT/framegen_sidecar.test" ;;
  all)
    build_layer "$S/layer/VkLayer_framegen.ancestor-Dec01.cpp" "$OUT/libVkLayer_framegen.test.so"
    build_sidecar "$S/sidecar/framegen_sidecar.ancestor-Dec01.cpp" "$OUT/framegen_sidecar.test"
    ;;
esac
echo "== done"
