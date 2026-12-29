#!/bin/bash
set -u
echo "== 设备状态 =="
echo "  游戏进程: $(pgrep -cf DevilMayCry5.exe 2>/dev/null || echo 0)"
echo "  sidecar:  $(systemctl is-active framegen-sidecar.service 2>/dev/null)"
echo "  看门狗:   $(systemctl is-active framegen-watchdog.timer 2>/dev/null)"
echo "  Vela:     $(systemctl is-active vela-npu.service 2>/dev/null)"
echo "  层:       $(stat -c %s /var/home/armada/npu-fg/fuse/layer/libVkLayer_framegen.so 2>/dev/null) bytes"
echo
echo "== 60 秒稳定性采样（每 15 秒）=="
for i in 1 2 3 4; do
  R=$(timeout 8 grep -o "real=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  E=$(timeout 8 grep -o "extraOk=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  F=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  if [ "$i" = "1" ]; then
    R1=${R:-0}; E1=${E:-0}; F1=${F:-0}
  fi
  sleep 15
  R=$(timeout 8 grep -o "real=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  E=$(timeout 8 grep -o "extraOk=[0-9]*" /tmp/fg-present.log 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  F=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '\n')
  R=${R:-0}; E=${E:-0}; F=${F:-0}
  echo "  窗口 $i: 游戏 $(( (R-R1)/15 )) fps | 插帧 $(( (E-E1)/15 )) fps | 输出 $(( (R-R1+E-E1)/15 )) fps | sidecar $(( (F-F1)/15 )) fps"
  R1=$R; E1=$E; F1=$F
done
echo
echo "== sidecar 最后一组统计 =="
timeout 8 grep "frames=" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1
echo
echo "== 看门狗最近是否重启过 =="
timeout 8 sudo -n journalctl -t framegen-watchdog --no-pager --since "-10 min" 2>/dev/null | tail -3
