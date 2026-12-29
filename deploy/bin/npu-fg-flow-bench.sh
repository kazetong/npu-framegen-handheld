#!/bin/bash
# Re-verified 2026-11-28: regenerate ctx with 2.47.0.260601, p50 12.76ms
set -eu
D="$HOME/npu-fg-retired-20261127"
B="$D/cbgen"
CTX="${1:-$B/outflowc/ifrnetflowc_ctx_20261128.bin}"
N="${2:-30}"
echo armada | sudo -S env LD_LIBRARY_PATH="$B/lib:/usr/lib64/vela-npu" ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
  "$D/ifrnet_bench" "$CTX" "$B/lib" "$N" 2>&1 | grep -v -E "m_mutex|QNN[0-9]\]" | tail -n 12
