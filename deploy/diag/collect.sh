#!/bin/bash
D=$(ls -dt "$HOME"/framegen-diag/run-* 2>/dev/null | head -1)
echo "== 最新 run: $D"
[ -n "$D" ] && { echo "--- cmd"; head -3 "$D/cmd.txt"; echo "--- fglayer/loader"; grep -iE "fglayer|VK_LOADER|FRAMEGEN|search path|Adding layer" "$D/stderr.log" 2>/dev/null | head -30; }
echo "--- sidecar err"; sudo tail -20 /var/lib/framegen-diag/sidecar.err 2>/dev/null
echo "--- status"; cat /run/user/1000/framegen-status.json
