#!/bin/bash
# 插帧维护：日志超 8MB 截断；备份文件每类保留最近 3 份
set -u
MAX=8388608
for f in /tmp/fg-present.log /var/lib/framegen-diag/sidecar.err /var/lib/framegen-diag/sidecar.out; do
  [ -f "$f" ] || continue
  sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$sz" -gt "$MAX" ]; then
    tail -c 1048576 "$f" > "$f.tmp" 2>/dev/null && cp -f "$f.tmp" "$f" && rm -f "$f.tmp"
  fi
done

prune() {
  local pattern="$1" keep="$2"
  local files
  files=$(ls -t $pattern 2>/dev/null | tail -n +$((keep+1)))
  [ -n "$files" ] && rm -f $files
}
prune "/var/home/armada/npu-fg/fuse/layer/libVkLayer_framegen.so.bak-*" 3
prune "/var/home/armada/npu-fg/fuse/framegen_sidecar.bak-*" 3
prune "/var/home/armada/.local/share/Steam/userdata/*/config/localconfig.vdf.bak-*" 3
prune "/etc/systemd/system/framegen-sidecar.service.d/*.bak-*" 2
prune "/var/home/armada/npu-fg/bin/*.bak-*" 2
exit 0
