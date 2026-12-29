#!/bin/bash
# 插帧 sidecar 看门狗：日志长时间不更新 + 确有客户端连接 + 有进程加载层 → 重启
# 扫描 /proc/*/maps 的结果带 10 秒缓存（连接数变化时立刻重扫），降低 15 秒周期的开销
set -u
LOG=/var/lib/framegen-diag/sidecar.err
SOCK=/var/home/armada/.cache/framegen/framegen.sock
CACHE=/run/framegen-watchdog.cache
now=$(date +%s)
mt=$(stat -c %Y "$LOG" 2>/dev/null || echo "$now")
age=$((now - mt))

# 已连接的客户端数
conn=0
if [ -e "$SOCK" ]; then
  conn=$(awk -v s="$SOCK" '$0 ~ s && $5 == "03" { c++ } END { print c+0 }' /proc/net/unix 2>/dev/null)
fi

# 有进程加载插帧层吗（游戏在跑）—— 结果缓存：10 秒内且连接数不变就复用
inuse=""
if [ -f "$CACHE" ]; then
  c_ts=""; c_inuse=""; c_conn=""
  read -r c_ts c_inuse c_conn < "$CACHE" 2>/dev/null || true
  if [ -n "${c_ts:-}" ] && [ "${c_conn:-}" = "${conn:-}" ] && [ $((now - c_ts)) -lt 10 ]; then
    inuse="$c_inuse"
  fi
fi
if [ -z "${inuse:-}" ]; then
  inuse=0
  for d in /proc/[0-9]*; do
    if grep -q "VkLayer_framegen" "$d/maps" 2>/dev/null; then inuse=1; break; fi
  done
  echo "$now $inuse $conn" > "$CACHE" 2>/dev/null || true
fi
[ "$inuse" -eq 1 ] || exit 0

# 没有客户端时 sidecar 只是在等 accept，不写日志是正常的，不该重启
[ "${conn:-0}" -ge 1 ] || exit 0

# 60 秒没产出 + 有客户端在用 = 判定卡死
if [ "$age" -ge 60 ]; then
  logger -t framegen-watchdog "sidecar stalled ${age}s while in use, restarting"
  systemctl reset-failed framegen-sidecar.service >/dev/null 2>&1
  systemctl restart framegen-sidecar.service
fi
