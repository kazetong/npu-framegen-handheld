#!/bin/bash
# NPU 插帧 安装脚本（Armada OS / AYN Odin 3）
# 用法：把整个目录拷到掌机，在目录里执行  bash install.sh
set -eu

ROOT="$(cd "$(dirname "$0")" && pwd)"
H="$HOME"
echo "========================================"
echo " NPU 插帧 安装程序"
echo " 用户: $USER   家目录: $H"
echo "========================================"

need_sudo() { sudo -n true 2>/dev/null || { echo "需要免密 sudo，请检查 /etc/sudoers.d/99-armada-nopasswd"; exit 1; }; }
need_sudo

echo
echo "[1/6] 检查 QNN 运行时（Vela 插件提供）..."
if [ -f /usr/lib64/vela-npu/libQnnHtp.so ]; then
  echo "  OK: /usr/lib64/vela-npu/libQnnHtp.so"
else
  echo "  警告：没找到 /usr/lib64/vela-npu/libQnnHtp.so"
  echo "  请先在 Decky 安装并启用一次 Vela（FSR4 超分），它会带 QNN 运行时。"
  echo "  继续安装也可以，但插帧服务会启动失败。"
fi

echo
echo "[2/6] 安装模型 / 二进制 / 着色器..."
mkdir -p "$H/npu-fg/fuse/layer" "$H/npu-fg/bin"
# 用 /. 拷贝整棵树：目录（layer/）不会被 cp 当成错误
cp -rf "$ROOT/files/npu-fg/fuse/." "$H/npu-fg/fuse/"
cp -rf "$ROOT/files/npu-fg/bin/." "$H/npu-fg/bin/"
chmod +x "$H/npu-fg/fuse/framegen_sidecar" 2>/dev/null || true
chmod +x "$H/npu-fg/bin/"*.sh 2>/dev/null || true
ls -la "$H/npu-fg/fuse/" | sed 's/^/  /'

echo
echo "[3/6] 注册 Vulkan 隐式层..."
mkdir -p "$H/.local/share/vulkan/implicit_layer.d"
sed "s#/var/home/armada#$H#g" "$ROOT/files/vulkan/VkLayer_framegen.json" \
  > "$H/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json"
echo "  -> $H/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json"

echo
echo "[4/6] 安装 systemd 服务（sidecar + 看门狗 + 维护）..."
# 所有 unit 里的 /var/home/armada 换成目标用户家目录
sed "s#/var/home/armada#$H#g" "$ROOT/files/systemd/framegen-sidecar.service" | sudo -n tee /etc/systemd/system/framegen-sidecar.service >/dev/null
sudo -n mkdir -p /etc/systemd/system/framegen-sidecar.service.d
for f in "$ROOT/files/systemd/dropins/"*.conf; do
  b=$(basename "$f")
  sed "s#/var/home/armada#$H#g" "$f" | sudo -n tee "/etc/systemd/system/framegen-sidecar.service.d/$b" >/dev/null
done
sudo -n mkdir -p /var/lib/framegen-diag
sudo -n chown "$(id -u):$(id -g)" /var/lib/framegen-diag
for u in framegen-watchdog.service framegen-watchdog.timer framegen-maintenance.service framegen-maintenance.timer; do
  sed "s#/var/home/armada#$H#g" "$ROOT/files/systemd/$u" | sudo -n tee "/etc/systemd/system/$u" >/dev/null
done
# 已安装副本里的脚本再替换家目录（不能改安装包本体，否则二次分发会双重替换）
for s in "$H/npu-fg/bin/"*.sh; do
  sed -i "s#/var/home/armada#$H#g" "$s"
done
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now framegen-sidecar.service
sudo -n systemctl enable --now framegen-watchdog.timer
sudo -n systemctl enable --now framegen-maintenance.timer
sleep 4
echo "  sidecar: $(systemctl is-active framegen-sidecar.service 2>/dev/null)"
echo "  watchdog: $(systemctl is-active framegen-watchdog.timer 2>/dev/null)"

echo
echo "[5/6] 安装 Decky 插件..."
DEST="$H/homebrew/plugins/framegen"
mkdir -p "$DEST"
cp -rf "$ROOT/files/decky/framegen/." "$DEST/"
sudo -n systemctl restart plugin_loader.service 2>/dev/null || true
echo "  -> $DEST"

echo
echo "[6/6] 自检..."
if systemctl is-active framegen-sidecar.service >/dev/null 2>&1; then
  echo "  插帧服务：运行中 ✓"
else
  echo "  插帧服务：未运行 ✗（看日志：journalctl -u framegen-sidecar.service -n 30）"
fi
echo
echo "========================================"
echo " 安装完成！"
echo " 用法：Decky 快捷菜单 →「NPU 插帧」→ 给游戏点「启用」→ 重启游戏"
echo " 提示：与 Vela 不冲突（开插帧会自动暂停 Vela，关游戏后自动恢复）"
echo "========================================"
