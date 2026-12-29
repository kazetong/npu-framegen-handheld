#!/bin/bash
set -u
echo "== 1. 退出游戏（避免休眠时 Proton/wine 卡住） =="
for p in $(pgrep -f "DevilMayCry5|601150" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 4
echo "  剩余游戏进程: $(pgrep -cf DevilMayCry5.exe 2>/dev/null || echo 0)"

echo
echo "== 2. 清理调试文件 =="
rm -f /tmp/fgdump-now
rm -rf /tmp/fgdump
echo "  已清理 /tmp/fgdump*"

echo
echo "== 3. 保留的状态 =="
echo "  DMC5 启动项: $(grep -A14 '"601150"' /var/home/armada/.local/share/Steam/userdata/<steamid>/config/localconfig.vdf 2>/dev/null | grep LaunchOptions | head -1 | cut -c1-120)"
echo "  sidecar:  $(systemctl is-active framegen-sidecar.service 2>/dev/null)（空闲待命，下次开 FG 游戏直接用）"
echo "  看门狗:   $(systemctl is-active framegen-watchdog.timer 2>/dev/null)"
echo "  Vela:     $(systemctl is-active vela-npu.service 2>/dev/null)（保持暂停，把 NPU 让给插帧）"
echo "  层:       $(stat -c %s /var/home/armada/npu-fg/fuse/layer/libVkLayer_framegen.so 2>/dev/null) bytes"

echo
echo "== 4. 检查无卡住的僵尸 =="
echo "  wine 残留: $(pgrep -cf 'wine|wineserver' 2>/dev/null || echo 0)"
echo "  steam 大屏: $(pgrep -cf 'gamescope' 2>/dev/null || echo 0) 个 gamescope"

echo
echo "== 5. 休眠 =="
sync
sudo -n systemctl suspend
echo "  suspend 命令已发出（SSH 会随之中断）"
