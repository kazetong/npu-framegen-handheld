#!/bin/bash
OUT="$HOME/framegen-diag/run-$(date +%m%d-%H%M%S)"
mkdir -p "$OUT"
export VK_LOADER_DEBUG=layer,error
printf '%s\n' "$@" > "$OUT/cmd.txt"
exec > >(tee -a "$OUT/stdout.log") 2> >(tee -a "$OUT/stderr.log" >&2)
exec "$@"
