#!/bin/bash
# 包一层游戏启动：把 Vulkan 层日志（vkShade Logger 走 stdout）落到
# ~/.cache/framegen/last-run.log，之后排障直接看这个文件。
# 用法（Steam 启动项）：framegen-log-run.sh %command%
log="${HOME}/.cache/framegen/run-$(date +%Y%m%d-%H%M%S).log"
mkdir -p "$(dirname "$log")"
ln -sfn "$log" "${HOME}/.cache/framegen/last-run.log"
printf '=== %s ===\n' "$(date -Is)" >>"$log"
env | grep -E '^(FG_|FRAMEGEN_|DXVK_|VKD3D_)' | sort >>"$log"
exec "$@" >>"$log" 2>&1
