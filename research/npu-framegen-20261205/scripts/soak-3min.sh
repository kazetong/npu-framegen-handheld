#!/bin/bash
set -u
echo "== 3 分钟稳定性测试 =="
R0=$(timeout 8 grep -o "real=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2); R0=${R0:-0}
E0=$(timeout 8 grep -o "extraOk=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2); E0=${E0:-0}
F0=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1 | cut -d= -f2); F0=${F0:-0}
T0=$(date +%s)
for i in $(seq 1 6); do
  sleep 30
  R=$(timeout 8 grep -o "real=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2); R=${R:-0}
  E=$(timeout 8 grep -o "extraOk=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2); E=${E:-0}
  F=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1 | cut -d= -f2); F=${F:-0}
  T=$(date +%s)
  DT=$((T-T0))
  DR=$((R-R0)); DE=$((E-E0)); DF=$((F-F0))
  if [ "$DR" -lt 0 ]; then DR=0; fi
  if [ "$DE" -lt 0 ]; then DE=0; fi
  if [ "$DF" -lt 0 ]; then DF=0; fi
  echo "  ${DT}s: 游戏 $((DR/DT)) | 插帧 $((DE/DT)) | 输出 $(((DR+DE)/DT)) fps | sidecar $((DF/DT)) fps"
done
echo
echo "== 看门狗（测试期间） =="
timeout 8 sudo -n journalctl -t framegen-watchdog --no-pager --since "-5 min" 2>/dev/null | tail -3
echo
echo "== 游戏进程 =="
pgrep -cf DevilMayCry5.exe 2>/dev/null || echo 0
