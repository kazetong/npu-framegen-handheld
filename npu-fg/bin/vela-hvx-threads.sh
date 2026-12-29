#!/bin/bash
# Vela NPU HVX 线程数一键切换
# 用法: sudo vela-hvx-threads.sh 2|4|8
set -u
[ "$(id -u)" = 0 ] || { echo "请用 root 运行"; exit 1; }
N="${1:-}"
case "$N" in
  2|4|8) ;;
  *) echo "用法: $0 2|4|8"; exit 1 ;;
esac

DROPIN=/etc/systemd/system/vela-npu.service.d/21-hvx-threads-n.conf
mkdir -p /etc/systemd/system/vela-npu.service.d

if [ "$N" = "2" ]; then
  rm -f "$DROPIN"
  echo "== 恢复官方安全档 2 线程 =="
else
  cat > "$DROPIN" <<EOF
[Service]
# 实验档：HTP v79 HVX 线程数 = $N（默认 20-hvx-threads.conf 里是 4）。
# 2 = 官方安全值；4 = 已验证（26k jobs / 0 错误）；8 = 实验，观察画面/错误。
Environment=FSR4NPUD_HVX_THREADS=$N
EOF
  echo "== 切到 $N 线程（实验）=="
fi

systemctl daemon-reload
systemctl restart vela-npu.service
sleep 5
echo "  服务: $(systemctl is-active vela-npu.service)"
echo "  环境: $(systemctl show vela-npu.service -p Environment --value | tr ' ' '\n' | grep -a HVX)"
echo
journalctl -u vela-npu.service --since "-1 min" --no-pager 2>/dev/null | grep -aiE "READY|self-check|thread|invalid|clamp|warn" | tail -6 | cut -c1-170 | sed 's/^/  /'
cat /run/vela-npu/diag/status.json 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print("  状态:", {k:d.get(k) for k in ("htp_arch","alloc","power_mode","power_corner","total_errors")})' 2>/dev/null
