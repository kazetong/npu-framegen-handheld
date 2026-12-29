#!/usr/bin/env python3
"""对比最后一对 cap/fused：通道序 + 内容差异。"""
import os

D = "/tmp/fgdump"


def load(f):
    with open(os.path.join(D, f), "rb") as fh:
        return fh.read()


def means(data):
    n = len(data) // 4
    if n == 0:
        return None
    s = [0, 0, 0, 0]
    for i in range(0, n * 4, 4):
        s[0] += data[i]; s[1] += data[i + 1]; s[2] += data[i + 2]; s[3] += data[i + 3]
    return [x / n for x in s]


def diff(a, b):
    n = min(len(a), len(b)) // 4
    d = 0
    for i in range(0, n * 4, 4):
        if a[i:i + 3] != b[i:i + 3]:
            d += 1
    return d, n


files = sorted(os.listdir(D)) if os.path.isdir(D) else []
caps = [f for f in files if f.startswith("cap_") and len(load(f)) == 399360]
fused = [f for f in files if f.startswith("fused_") and len(load(f)) == 399360]
print("cap 帧:", caps, " fused 帧:", fused)
if not caps or not fused:
    raise SystemExit(0)

# 只保留有内容的帧（通道均值 > 1）
caps = [f for f in caps if sum(means(load(f))[:3]) > 3]
fused = [f for f in fused if sum(means(load(f))[:3]) > 3]
if not caps or not fused:
    print("没有有效内容的帧")
    raise SystemExit(0)

c, f = caps[-1], fused[-1]
dc, df = load(c), load(f)
mc, mf = means(dc), means(df)
print()
print("对比 %s vs %s" % (c, f))
print("  cap   : b0=%.1f b1=%.1f b2=%.1f" % tuple(mc[:3]))
print("  fused : b0=%.1f b1=%.1f b2=%.1f" % tuple(mf[:3]))
d, n = diff(dc, df)
print("  内容差异: %d/%d (%.1f%%)  <- 应 >0（插的是新帧）" % (d, n, d * 100.0 / max(n, 1)))
swap = abs(mf[0] - mc[2]) + abs(mf[2] - mc[0]) + abs(mf[1] - mc[1])
same = abs(mf[0] - mc[0]) + abs(mf[2] - mc[2]) + abs(mf[1] - mc[1])
print("  R/B互换误差=%.1f | 通道一致误差=%.1f" % (swap, same))
print("  => " + ("fused 与 cap 通道序相反（R/B 互换），黄由通道序造成" if swap < same * 0.8 else "通道序一致"))
