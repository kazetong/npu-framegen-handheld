#!/bin/bash
set -u
D=/var/home/armada/npu-fg-retired-20261127
B=$D/cbgen
CTX=$B/flow120/flow120_ctx_20261128.bin
DIR=/var/home/armada/.cache/npu-fg
OUT=$DIR/selftest.json
LOG=$DIR/selftest.log
N="${1:-30}"
mkdir -p "$DIR"
chmod 777 "$DIR"
[ -f "$CTX" ] || { echo "missing ctx: $CTX" > "$LOG"; exit 1; }
line=$(echo armada | sudo -S env LD_LIBRARY_PATH="$B/lib:/usr/lib64/vela-npu" ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
  "$D/ifrnet_bench" "$CTX" "$B/lib" "$N" 2>&1 | grep -E "execute ms" | tail -n1)
echo "$line" >> "$LOG"
min=$(printf '%s' "$line" | sed -n 's/.*min \([0-9.]*\).*/\1/p')
p50=$(printf '%s' "$line" | sed -n 's/.*p50 \([0-9.]*\).*/\1/p')
p90=$(printf '%s' "$line" | sed -n 's/.*p90 \([0-9.]*\).*/\1/p')
max=$(printf '%s' "$line" | sed -n 's/.*max \([0-9.]*\).*/\1/p')
if [ -n "$p50" ]; then
  printf '{"ok":true,"model":"IFRNet flow 120x208 INT8","n":%s,"minMs":%s,"p50Ms":%s,"p90Ms":%s,"maxMs":%s,"ts":"%s"}\n' \
    "$N" "${min:-0}" "$p50" "${p90:-0}" "${max:-0}" "$(date -Is)" > "$OUT"
else
  printf '{"ok":false,"model":"IFRNet flow 120x208 INT8","error":"no execute line"}\n' > "$OUT"
fi
chmod 666 "$OUT" "$LOG" 2>/dev/null
rm -f /run/user/1000/npu-fg-selftest.pid 2>/dev/null
cat "$OUT"
