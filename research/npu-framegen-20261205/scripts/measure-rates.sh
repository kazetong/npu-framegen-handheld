#!/bin/bash
set -u
echo "== 采样 1 =="
L1=$(timeout 8 grep -E "^\[[0-9]+\].*extraOk=" /tmp/fg-present.log 2>/dev/null | tail -1)
S1=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1)
echo "  $L1 | $S1"
sleep 15
echo "== 采样 2 =="
L2=$(timeout 8 grep -E "^\[[0-9]+\].*extraOk=" /tmp/fg-present.log 2>/dev/null | tail -1)
S2=$(timeout 8 grep -o "frames=[0-9]*" /var/lib/framegen-diag/sidecar.err 2>/dev/null | tail -1)
echo "  $L2 | $S2"

echo
python3 - "$L1" "$L2" "$S1" "$S2" <<'PYEOF'
import re, sys
l1, l2, s1, s2 = sys.argv[1:5]
def parse(line):
    m = re.search(r"^\[(\d+)\].*real=(\d+)\s+extraOk=(\d+)\s+extraFail=(\d+)\s+acqFail=(\d+)", line)
    if not m: return None
    return tuple(int(x) for x in m.groups())
a, b = parse(l1), parse(l2)
def frames(s):
    m = re.search(r"frames=(\d+)", s or "")
    return int(m.group(1)) if m else None
fa, fb = frames(s1), frames(s2)
print()
if a and b:
    dt = max(b[0] - a[0], 1)
    print("测量窗口: %d 秒" % dt)
    print("  游戏 present: %.1f fps" % ((b[1] - a[1]) / dt))
    print("  插帧 present: %.1f fps" % ((b[2] - a[2]) / dt))
    print("  合成输出:     %.1f fps" % ((b[1] - a[1] + b[2] - a[2]) / dt))
    print("  acquire 失败: %d 次" % (b[4] - a[4]))
    print("  extra 失败:   %d 次" % (b[3] - a[3]))
else:
    print("日志解析失败:", l1, l2)
if fa is not None and fb is not None:
    print("  sidecar 处理: %.1f fps" % ((fb - fa) / 15.0))
PYEOF
