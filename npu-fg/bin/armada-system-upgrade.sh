#!/bin/bash
# Armada 系统升级（带中文输入法自动恢复）
# 用法: sudo /var/home/armada/npu-fg/bin/armada-system-upgrade.sh
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "请用 root 运行"; exit 1; }
IME_PKGS="fcitx5 fcitx5-chinese-addons fcitx5-gtk fcitx5-qt"

echo "== 1. 清掉本地 rpm-ostree 层（输入法等）=="
rpm-ostree reset || true

echo "== 2. bootc 升级 =="
bootc upgrade

echo "== 3. 重新装回中文输入法 =="
rpm-ostree install --idempotent $IME_PKGS

echo "== 完成：执行 reboot 生效 =="
