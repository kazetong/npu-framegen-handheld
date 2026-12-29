#!/bin/bash
# 安装 NPU 插帧 Decky 插件（需要 root 写 ~/homebrew/plugins）
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DST="$HOME/homebrew/plugins/framegen"
sudo rm -rf "$DST"
sudo cp -r "$SRC" "$DST"
sudo rm -f "$DST/install.sh"
echo "installed to $DST"
