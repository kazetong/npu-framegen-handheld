"""NPU 插帧 Decky 插件后端。

职责：
  1. 启动/停止 framegen sidecar（NPU 光流 + 融合）
  2. 读写每个游戏的启动项（注入/移除 FG 环境变量）
  3. 汇报状态：sidecar 统计、真实输出帧率（游戏 + 插帧）、层安装、NPU 冲突

说明：本文件为 2026-12-05 重写版（原文件在编码转换中被破坏）。
"""

import json
import os
import re
import subprocess
import time

SOCKET = os.path.expanduser("~/.cache/framegen/framegen.sock")
LOG_PATH = "/var/lib/framegen-diag/sidecar.err"
PRESENT_LOG = "/tmp/fg-present.log"
LAYER_PATH = "/var/home/armada/npu-fg/fuse/layer/libVkLayer_framegen.so"
SERVICE = "framegen-sidecar.service"
STEAM_ROOT = os.path.expanduser("~/.local/share/Steam")
STEAM_RUNNING_MSG = "Steam 正在运行，请先退出 Steam 再操作（否则改动会被覆盖）"

# 注入到游戏启动项的环境变量（顺序即写法）
LAUNCH_TOKENS = [
    "GAMESCOPE_FRAMEGEN_SOCKET=" + SOCKET,
    "FRAMEGEN_NPU=1",
    "ENABLE_GAMESCOPE_WSI=0",
    "FG_EXTRA_PRESENT=1",
    "FG_SUBMIT_EVERY=1",
    "FG_FUSE_FULL=1",
    "FG_FUSE_MAX_H=540",
    "FG_MAX_FUSED_AGE=2",
    # 冲突插件屏蔽：Vela NPU 三个隐式层 + LSFG-VK 插帧层
    "DISABLE_VELA_NPU=1",
    "DISABLE_VELA_NPUSR=1",
    "DISABLE_VELA_NPUFG=1",
    "DISABLE_LSFGVK=1",
]

ENV_HINT = {
    "launchTokens": LAUNCH_TOKENS,
    "note": "写入启动项后需要重启游戏生效",
}


# ---------------------------------------------------------------- 基础工具
def _run(cmd, timeout=8):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def _systemctl(action, service=SERVICE):
    return _run(["sudo", "-n", "systemctl", action, service])


def _is_running():
    rc, out = _run(["systemctl", "is-active", SERVICE])
    return out.strip() == "active"


def stop_vela_npu():
    """屏蔽冲突插件：Vela NPU 守护进程会和插帧抢 NPU，开插帧时先停掉。

    游戏退出后 sidecar 空闲 30 秒会自动把它恢复（侧车内置逻辑）。
    """
    try:
        rc, out = _run(["sudo", "-n", "systemctl", "stop", "vela-npu.service"], timeout=8)
        return {"ok": rc == 0, "detail": (out or "").strip()[:200]}
    except Exception:
        return {"ok": False, "detail": "stop vela failed"}


def start_sidecar():
    stop_vela_npu()
    _systemctl("reset-failed")
    rc, out = _systemctl("start")
    return {"ok": rc == 0, "running": _is_running(), "detail": out.strip()[:200]}


def stop_sidecar():
    rc, out = _systemctl("stop")
    return {"ok": rc == 0, "running": _is_running(), "detail": out.strip()[:200]}


def _stats_age():
    try:
        return round(time.time() - os.stat(LOG_PATH).st_mtime, 1)
    except OSError:
        return None


def _read_stats():
    """解析 sidecar 的统计行（键序可能变化，逐键匹配更稳）。"""
    result = {"frames": 0, "dropped": 0, "quantMs": 0, "inferMs": 0,
              "fuseMs": 0, "outcopyMs": 0, "flowPx": 0, "inDiff": 0, "totalMs": 0}
    try:
        with open(LOG_PATH, "r", errors="replace") as handle:
            lines = handle.readlines()[-200:]
    except OSError:
        return result
    num = r"([\d.]+)"
    for line in reversed(lines):
        if "frames=" not in line:
            continue
        m_frames = re.search(r"frames=(\d+)", line)
        m_quant = re.search(r"quant=" + num, line)
        if not (m_frames and m_quant):
            continue
        m_drop = re.search(r"dropped=(\d+)", line)
        m_infer = re.search(r"infer=" + num, line)
        m_fuse = re.search(r"fuse=" + num, line)
        m_copy = re.search(r"outcopy=" + num, line)
        m_flow = re.search(r"flowPx=" + num, line)
        m_diff = re.search(r"inDiff=" + num, line)
        result.update({
            "frames": int(m_frames.group(1)),
            "dropped": int(m_drop.group(1)) if m_drop else 0,
            "quantMs": float(m_quant.group(1)),
            "inferMs": float(m_infer.group(1)) if m_infer else 0.0,
            "fuseMs": float(m_fuse.group(1)) if m_fuse else 0.0,
            "outcopyMs": float(m_copy.group(1)) if m_copy else 0.0,
            "flowPx": float(m_flow.group(1)) if m_flow else 0.0,
            "inDiff": float(m_diff.group(1)) if m_diff else 0.0,
        })
        result["totalMs"] = round(result["quantMs"] + result["inferMs"] +
                                  result["fuseMs"] + result["outcopyMs"], 2)
        break
    return result


_FPS_EMA = {"game": 0.0, "fg": 0.0, "out": 0.0, "last_t": 0}


def _read_present():
    """从层的 present 计数器推算真实输出帧率。

    层的日志行形如：
      [<epoch>] real=6000 extraOk=2421 extraFail=0 acqFail=0
    连续两行即可算出游戏帧率、插帧帧率和输出帧率。
    注意：层时间戳是整秒（重建层之前不改），所以对读数做 EMA 平滑，
    避免 QAM 里 fps 每 2 秒跳一次。
    """
    raw = {"game": 0.0, "fg": 0.0, "out": 0.0}
    rows = []
    try:
        with open(PRESENT_LOG, "r", errors="replace") as handle:
            lines = handle.readlines()[-40:]
    except OSError:
        lines = []
    for line in lines:
        match = re.search(r"\[(\d+)\].*real=(\d+)\s+extraOk=(\d+)", line)
        if match:
            rows.append((int(match.group(1)), int(match.group(2)), int(match.group(3))))
    if len(rows) >= 2:
        (t0, r0, e0), (t1, r1, e1) = rows[-2], rows[-1]
        dt = max(t1 - t0, 1)
        raw["game"] = (r1 - r0) / float(dt)
        raw["fg"] = (e1 - e0) / float(dt)
        raw["out"] = raw["game"] + raw["fg"]

    # EMA 平滑；没有新日志（游戏已退）时衰减归零
    fresh = bool(rows) and rows[-1][0] != _FPS_EMA["last_t"]
    if rows:
        _FPS_EMA["last_t"] = rows[-1][0]
    alpha = 0.35
    for key in ("game", "fg", "out"):
        prev = _FPS_EMA[key]
        if fresh and raw[key] > 0:
            _FPS_EMA[key] = raw[key] if prev <= 0 else prev * (1 - alpha) + raw[key] * alpha
        else:
            _FPS_EMA[key] = prev * 0.5
    return {"gameFps": round(_FPS_EMA["game"], 1),
            "fgFps": round(_FPS_EMA["fg"], 1),
            "outFps": round(_FPS_EMA["out"], 1)}


def _sock_connected():
    count = 0
    try:
        with open("/proc/net/unix", "r", errors="replace") as handle:
            for line in handle:
                if SOCKET in line:
                    parts = line.split()
                    if len(parts) >= 7 and parts[5] == "03":
                        count += 1
    except OSError:
        pass
    return count


def _vela_active():
    rc, out = _run(["systemctl", "is-active", "vela-npu.service"])
    return out.strip() == "active"


def _layer_installed():
    return os.path.exists(LAYER_PATH)


def _localconfigs():
    userdata = os.path.join(STEAM_ROOT, "userdata")
    for root, dirs, _files in os.walk(userdata):
        candidate = os.path.join(root, "localconfig.vdf")
        if os.path.exists(candidate):
            yield candidate
        dirs[:] = [d for d in dirs if d.isdigit() or d == "config"]


def _read_apps(text):
    """从 localconfig.vdf 解析 apps 段：appid -> LaunchOptions 与 LastPlayed。

    apps 段嵌在 Software/Valve/Steam 下面（深度不是固定 2），所以先定位
    "apps" 的深度，再在那一层识别 appid 块；每个 app 块内部还有嵌套的
    cloud{}，必须在 app 块深度上读键值，否则会在第一个右花括号处截断。
    """
    apps = {}
    depth = 0
    apps_depth = None
    app_depth = None
    current = None
    expect_apps = False
    for line in text.splitlines():
        stripped = line.strip()
        prev_depth = depth
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

        if stripped == '"apps"':
            expect_apps = True
            continue
        if expect_apps:
            if depth > prev_depth:
                apps_depth = depth
            expect_apps = False
            continue

        if apps_depth is None:
            continue
        if depth < apps_depth:
            apps_depth = None
            current = None
            app_depth = None
            continue

        if depth == apps_depth and stripped.startswith('"') and stripped.endswith('"'):
            key = stripped.strip('"')
            if key.isdigit():
                current = key
                apps.setdefault(current, {"options": "", "last": 0})
                app_depth = apps_depth + 1
            continue

        if current is not None and app_depth is not None and depth == app_depth:
            if stripped.startswith('"LaunchOptions"'):
                parts = stripped.split('"')
                if len(parts) >= 4:
                    apps[current]["options"] = parts[3]
            elif stripped.startswith('"LastPlayed"'):
                parts = stripped.split('"')
                if len(parts) >= 4 and parts[3].isdigit():
                    apps[current]["last"] = int(parts[3])
    return apps


def _app_name(appid):
    import glob
    for root in _library_roots():
        for path in glob.glob(os.path.join(root, "steamapps", "appmanifest_%s.acf" % appid)):
            try:
                with open(path, "r", errors="replace") as handle:
                    for line in handle:
                        if '"name"' in line:
                            return line.split('"name"')[1].strip().strip('"').strip()
            except OSError:
                continue
    return ""


def _library_roots():
    """所有 Steam 库根目录（内置库 + libraryfolders.vdf 里登记的 + 外置卡兜底）。"""
    import glob
    roots = [STEAM_ROOT]
    vdf = os.path.join(STEAM_ROOT, "steamapps", "libraryfolders.vdf")
    try:
        with open(vdf, "r", errors="replace") as handle:
            for line in handle:
                match = re.search(r'"path"\s+"([^"]+)"', line)
                if match:
                    roots.append(match.group(1))
    except OSError:
        pass
    # 外置卡兜底（libraryfolders 缺失/过期时）
    roots.extend(glob.glob("/run/media/*/SteamLibrary"))
    roots.extend(glob.glob("/run/media/*/*/SteamLibrary"))
    seen, out = set(), []
    for root in roots:
        if root not in seen and os.path.isdir(root):
            seen.add(root)
            out.append(root)
    return out


_GAMES_CACHE = {"t": 0.0, "rows": None}
_GAMES_TTL = 1.0


def _game_rows(limit=12):
    """游戏列表带 1 秒 TTL 缓存（QAM 轮询时避免反复 walk userdata + 读 appmanifest）。"""
    now = time.time()
    rows = _GAMES_CACHE["rows"]
    if rows is None or now - _GAMES_CACHE["t"] > _GAMES_TTL:
        rows = _scan_game_rows()
        _GAMES_CACHE["rows"] = rows
        _GAMES_CACHE["t"] = now
    return rows[:int(limit)]


def _scan_game_rows():
    apps = {}
    for path in _localconfigs():
        try:
            with open(path, "r", encoding="utf-8", errors="surrogateescape") as handle:
                text = handle.read()
        except OSError:
            continue
        for appid, info in _read_apps(text).items():
            if info["last"] <= 0:
                continue
            prev = apps.get(appid)
            if prev is None or info["last"] > prev["last"]:
                apps[appid] = info
    rows = sorted(apps.items(), key=lambda kv: kv[1]["last"], reverse=True)[:80]
    out = []
    for appid, info in rows:
        tokens = info["options"].split()
        enabled = "FRAMEGEN_NPU=1" in tokens
        want_sock = "GAMESCOPE_FRAMEGEN_SOCKET=" + SOCKET
        has_sock = want_sock in tokens
        out.append({
            "appid": appid,
            "name": _app_name(appid) or ("App %s" % appid),
            "options": info["options"],
            "last": info["last"],
            "enabled": enabled,
            "hasSocket": has_sock,
            "oldSocket": any(t.startswith("GAMESCOPE_FRAMEGEN_SOCKET=") for t in tokens) and not has_sock,
        })
    return out


def _rewrite_launch(appid, enable):
    """通过 CEF 写入启动项（Steam 的 vdf 由 Steam 自己落盘）。"""
    return {"appid": appid, "enable": enable}


# ---------------------------------------------------------------- Decky 入口
class Plugin:
    async def _status(self):
        running = _is_running()
        payload = {
            "running": running,
            "layerInstalled": _layer_installed(),
            "socket": SOCKET,
            "sockConnected": _sock_connected(),
            "stats": _read_stats(),
            "statsAge": _stats_age(),
            "present": _read_present(),
            "velaNpuActive": _vela_active(),
        }
        games = _game_rows(50)
        payload["launchEnabled"] = sum(1 for g in games if g["enabled"])
        payload["launchMissingSocket"] = sum(1 for g in games if g["enabled"] and not g["hasSocket"])
        payload["lsfgConflict"] = sum(1 for g in games if "LSFG" in (g["options"] or "").upper())
        payload["games"] = games[:12]
        return payload

    async def get_status(self):
        return await self._status()

    async def toggle(self):
        if _is_running():
            stop_sidecar()
        else:
            start_sidecar()
        return await self._status()

    async def start(self):
        start_sidecar()
        return await self._status()

    async def stop(self):
        stop_sidecar()
        return await self._status()

    async def get_env_hint(self):
        return dict(ENV_HINT)

    async def list_games(self, limit=12):
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 12
        return {"games": _game_rows(limit), "tokens": LAUNCH_TOKENS,
                "steamRunning": _is_running()}

    async def enable_launch(self):
        return {"games": _game_rows(12), "tokens": LAUNCH_TOKENS, "action": "enable"}

    async def disable_launch(self):
        return {"games": _game_rows(12), "tokens": LAUNCH_TOKENS, "action": "disable"}

    async def _main(self):
        return None

    async def _unload(self):
        return None
