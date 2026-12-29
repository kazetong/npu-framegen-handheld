"""
NPU 插帧 Decky 插件后端。

职责：
  1. 启动 / 停止 framegen sidecar（NPU 光流 + GPU 合成）
  2. 管理 Vulkan 层启用所需的启动项环境变量（FRAMEGEN_NPU + socket 路径）
  3. 与 Vela FSR4 服务互斥（两者都用 NPU/ADSP）
  4. 给前端暴露状态（帧率、处理帧数、延迟、冲突提示）

sidecar 需要 root（fastrpc / ADSP）。本机已配 sudo 免密。
"""

import os
import re
import glob
import json
import shutil
import subprocess
import logging
import time

logger = logging.getLogger("framegen")

NPU_FG = "/var/home/armada/npu-fg/fuse"
SIDECAR_BIN = f"{NPU_FG}/framegen_sidecar"
SOCKET = "/run/user/1000/gamescope-framegen.sock"
PIDFILE = "/run/user/1000/framegen-sidecar.pid"
VELA_STOPPED_FLAG = "/run/user/1000/framegen-vela-stopped"
SIDECAR_ENV = {
    "LD_LIBRARY_PATH": "/var/home/armada/npu-fg/cbgen/lib:/usr/lib64/vela-npu",
    "ADSP_LIBRARY_PATH": "/usr/lib/rfsa/adsp",
}
LAYER_ENV_NAME = "FRAMEGEN_NPU"
LAYER_MANIFEST = os.path.expanduser("~/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json")
VELA_SERVICE = "vela-npu.service"

# sidecar 日志（用于读状态/排障）
LOG_PATH = "/tmp/framegen-sidecar.log"
STATUS_PATH_CANDIDATES = [
    "/run/user/1000/framegen-status.json",
    "/tmp/framegen-status.json",
]

STEAM_DIRS = [
    os.path.expanduser("~/.local/share/Steam"),
    os.path.expanduser("~/.steam/steam"),
]

# 启动项需要同时设置「层开关」和「socket 路径」，layer 没有 socket 环境变量会直接 inactive
LAUNCH_TOKENS = [
    f"GAMESCOPE_FRAMEGEN_SOCKET={SOCKET}",
    "FRAMEGEN_NPU=1",
]
ENV_HINT = " ".join(LAUNCH_TOKENS) + " %command%"
UNWANTED_PREFIXES = ("DISABLE_FRAMEGEN_NPU=1", "FRAMEGEN_NPU=0")
UNWANTED_TOKEN_RE = re.compile(r"^(GAMESCOPE_FRAMEGEN_SOCKET=|FRAMEGEN_NPU=0$|DISABLE_FRAMEGEN_NPU=1$)")

STEAM_RUNNING_MSG = "Steam 正在运行，请先退出 Steam 再操作（否则改动会被覆盖）"
STEAM_PROC_RE = r"(steamwebhelper|/usr/bin/steam$|/steam$|steam -)"

# 小黄鸭 LSFG 的启动项特征（同时启用会双插帧抢 GPU）
LSFG_RE = re.compile(r"(\.lsfg|lsfg-vk|LSFGVK|ENABLE_LSFGVK|DISABLE_LSFG=0)")

_sidecar_proc = None


def _run(cmd, timeout=5, capture=True):
    try:
        return subprocess.run(cmd, capture_output=capture, text=True,
                              timeout=timeout, check=False, **({} if capture else {}))
    except Exception:  # noqa: BLE001
        return None


def _sudo(cmd, timeout=10):
    return _run(["sudo", "-n"] + cmd, timeout=timeout, capture=True)


def _pgrep(pattern):
    out = _run(["pgrep", "-af", pattern], timeout=3)
    if not out or not out.stdout.strip():
        return []
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = line.split(None, 1)
        if parts:
            rows.append((int(parts[0]), parts[1] if len(parts) > 1 else ""))
    return rows


def _sidecar_pids():
    """只认「可执行文件 + 我们自己的 socket」的实例，避免误杀手动调试实例"""
    pids = []
    for pid, cmdline in _pgrep("framegen_sidecar"):
        if SOCKET in cmdline:
            pids.append(pid)
    return pids


def _is_running():
    if _sidecar_pids():
        return True
    # 进程没了但 socket 残留：清理掉，避免误导
    if os.path.exists(SOCKET):
        _sudo(["rm", "-f", SOCKET])
    return False


def _read_stats():
    """优先读 sidecar 写的状态文件，读不到再退回解析日志"""
    for path in STATUS_PATH_CANDIDATES:
        try:
            with open(path, "r") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            continue

    # 兜底：解析日志
    try:
        with open(LOG_PATH, "r", errors="replace") as handle:
            lines = handle.readlines()[-40:]
    except OSError:
        out = _sudo(["cat", LOG_PATH])
        lines = (out.stdout.splitlines()[-40:] if out and out.stdout else [])

    result = {}
    for line in reversed(lines):
        match = re.search(
            r"frames=(\d+)\s+dropped=(\d+)\s+quant=([\d.]+)\s+infer=([\d.]+)"
            r"(?:\s+fuse=([\d.]+))?\s+outcopy=([\d.]+)",
            line,
        )
        if match:
            result["frames"] = int(match.group(1))
            result["dropped"] = int(match.group(2))
            result["quantMs"] = float(match.group(3))
            result["inferMs"] = float(match.group(4))
            result["fuseMs"] = float(match.group(5)) if match.group(5) else 0.0
            result["copyMs"] = float(match.group(6))
            result["totalMs"] = round(
                result["quantMs"] + result["inferMs"] + result["fuseMs"] + result["copyMs"], 2
            )
            break
    return result


# ---------------------------------------------------------------- NPU 互斥


def _vela_active():
    out = _run(["systemctl", "is-active", VELA_SERVICE], timeout=3)
    return bool(out and out.stdout.strip() == "active")


def _stop_vela():
    """停 Vela FSR4 服务，让出 NPU/ADSP；返回是否确实停过"""
    if not _vela_active():
        return False
    _sudo(["systemctl", "stop", VELA_SERVICE])
    time.sleep(0.5)
    if _vela_active():
        return False
    try:
        with open(VELA_STOPPED_FLAG, "w") as handle:
            handle.write("1")
    except OSError:
        pass
    return True


def _restore_vela():
    """只有当我们停过 Vela 时才恢复"""
    if not os.path.exists(VELA_STOPPED_FLAG):
        return False
    _sudo(["systemctl", "start", VELA_SERVICE])
    try:
        os.unlink(VELA_STOPPED_FLAG)
    except OSError:
        pass
    return True


# ---------------------------------------------------------------- sidecar


def start_sidecar():
    global _sidecar_proc
    if _is_running():
        return {"ok": True, "message": "已在运行"}

    if not os.path.exists(SIDECAR_BIN):
        return {"ok": False, "error": f"找不到 {SIDECAR_BIN}"}

    # NPU 互斥：Vela FSR4 常驻会抢 DSP
    vela_stopped = _stop_vela()

    if os.path.exists(SOCKET):
        _sudo(["rm", "-f", SOCKET])

    env_args = [f"{k}={v}" for k, v in SIDECAR_ENV.items()]
    cmd = ["sudo", "-n", "env"] + env_args + [SIDECAR_BIN, SOCKET]

    try:
        with open(LOG_PATH, "wb") as log_file:
            _sidecar_proc = subprocess.Popen(
                cmd, stdout=log_file, stderr=log_file,
                env=os.environ.copy(), start_new_session=True,
            )
    except FileNotFoundError:
        return {"ok": False, "error": "找不到 sudo"}
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error)}

    # 等 socket 出现（QNN 初始化约 5-8 秒）
    for _ in range(80):
        if os.path.exists(SOCKET):
            _sudo(["chmod", "666", SOCKET])
            pids = _sidecar_pids()
            if pids:
                try:
                    with open(PIDFILE, "w") as handle:
                        handle.write(str(pids[0]))
                except OSError:
                    pass
            time.sleep(0.3)
            return {"ok": True, "message": "已启动", "velaStopped": vela_stopped}
        time.sleep(0.25)

    return {"ok": False, "error": "启动超时，检查 /tmp/framegen-sidecar.log"}


def stop_sidecar():
    global _sidecar_proc
    pids = []
    try:
        with open(PIDFILE) as handle:
            pids = [int(handle.read().strip())]
    except (OSError, ValueError):
        pids = _sidecar_pids()

    for pid in pids:
        _sudo(["kill", str(pid)])
    # 等进程退出
    for _ in range(20):
        if not _sidecar_pids():
            break
        time.sleep(0.1)
    # 兜底：只杀本 socket 的实例
    for pid in _sidecar_pids():
        _sudo(["kill", "-9", str(pid)])

    if os.path.exists(SOCKET):
        _sudo(["rm", "-f", SOCKET])
    try:
        os.unlink(PIDFILE)
    except OSError:
        pass
    _sidecar_proc = None
    vela_restored = _restore_vela()
    return {"ok": True, "velaRestored": vela_restored}


def layer_installed():
    return os.path.exists(LAYER_MANIFEST)


# ---------------------------------------------------------------- Steam 启动项


def _steam_running():
    out = _run(["pgrep", "-f", STEAM_PROC_RE], timeout=3)
    return bool(out and out.stdout.strip())


def _localconfigs():
    """真实路径去重：~/.steam/steam 常是 ~/.local/share/Steam 的软链"""
    paths = []
    seen = set()
    for root in STEAM_DIRS:
        pattern = os.path.join(root, "userdata", "*", "config", "localconfig.vdf")
        for path in glob.glob(pattern):
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            paths.append(path)
    return paths


def _transform(options, enable):
    """在启动选项里加/去「层开关 + socket 路径」，保持 %command% 与既有前缀顺序"""
    tokens = [tok for tok in (options or "").split() if not UNWANTED_TOKEN_RE.match(tok)]
    if enable:
        tokens = [tok for tok in tokens if tok not in LAUNCH_TOKENS]
        # 环境变量必须放在最前面（armada-game-launch / lsfg wrapper 之前），
        # 放到 %command% 前面会变成 wrapper 的参数而不是环境变量
        for token in reversed(LAUNCH_TOKENS):
            tokens.insert(0, token)
    else:
        tokens = [tok for tok in tokens if tok not in LAUNCH_TOKENS]
    return " ".join(tokens)


def _read_apps(text):
    """粗解析：返回 [{appid, start, end, launch_start, launch_end, value}]，字符偏移"""
    lines = text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    app_re = re.compile(r'^\t{5}"(\d+)"\s*$')
    app_lines = [i for i, line in enumerate(lines) if app_re.match(line)]
    apps = []
    for index, line_no in enumerate(app_lines):
        appid = app_re.match(lines[line_no]).group(1)
        start = offsets[line_no]
        stop = len(lines)
        next_line = app_lines[index + 1] if index + 1 < len(app_lines) else None
        for scan in range(line_no + 1, len(lines)):
            if next_line is not None and scan == next_line:
                stop = scan
                break
            stripped = lines[scan].lstrip("\t").rstrip()
            if stripped == "}":
                stop = scan
                break
        end = offsets[stop]
        block = "".join(lines[line_no:stop])
        launch = re.search(r'(?m)^\t{6}"LaunchOptions"\t\t"(.*)"[ \t]*$', block)
        entry = {"appid": appid, "start": start, "end": end,
                 "launch_start": None, "launch_end": None, "value": ""}
        if launch:
            entry["launch_start"] = start + launch.start(1)
            entry["launch_end"] = start + launch.end(1)
            entry["value"] = launch.group(1)
        apps.append(entry)
    return apps


def _apply(path, enable, only_appid=None):
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as handle:
        text = handle.read()

    apps = _read_apps(text)
    edits = []
    for app in apps:
        if only_appid and app["appid"] != only_appid:
            continue
        # 只动本来就有启动选项的游戏
        if app["launch_start"] is None:
            continue
        new_value = _transform(app["value"], enable)
        if new_value == app["value"]:
            continue
        edits.append((app["launch_start"], app["launch_end"], new_value))

    if not edits:
        return 0

    backup = f"{path}.bak-framegen-{time.strftime('%Y%m%d%H%M%S')}"
    shutil.copy2(path, backup)

    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]

    tmp = f"{path}.framegen.tmp"
    with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return len(edits)


def _launch_status():
    enabled, total, lsfg, missing_socket = 0, 0, 0, 0
    for path in _localconfigs():
        try:
            with open(path, "r", encoding="utf-8", errors="surrogateescape") as handle:
                text = handle.read()
        except OSError:
            continue
        for app in _read_apps(text):
            if app["launch_start"] is None:
                continue
            total += 1
            tokens = app["value"].split()
            if "FRAMEGEN_NPU=1" in tokens:
                enabled += 1
                if not any(tok.startswith("GAMESCOPE_FRAMEGEN_SOCKET=") for tok in tokens):
                    missing_socket += 1
            if LSFG_RE.search(app["value"] or ""):
                lsfg += 1
    return {
        "launchEnabled": enabled,
        "launchTotal": total,
        "launchMissingSocket": missing_socket,
        "lsfgConflict": lsfg,
        "steamRunning": _steam_running(),
    }


def set_launch_options(enable, only_appid=None):
    if _steam_running():
        return {"ok": False, "error": STEAM_RUNNING_MSG}
    paths = _localconfigs()
    if not paths:
        return {"ok": False, "error": "找不到 Steam localconfig.vdf"}
    changed = 0
    try:
        for path in paths:
            changed += _apply(path, enable, only_appid or None)
    except OSError as error:
        return {"ok": False, "error": str(error)}
    return {"ok": True, "changed": changed}


class Plugin:
    async def _status(self):
        running = _is_running()
        payload = {
            "running": running,
            "layerInstalled": layer_installed(),
            "velaNpuActive": _vela_active(),
            "socket": SOCKET,
            "stats": _read_stats(),
        }
        payload.update(_launch_status())
        return payload

    async def get_status(self):
        return await self._status()

    async def start(self):
        result = start_sidecar()
        payload = await self._status()
        payload.update(result)
        return payload

    async def stop(self):
        stop_sidecar()
        return await self._status()

    async def toggle(self):
        if _is_running():
            stop_sidecar()
        else:
            start_sidecar()
        return await self._status()

    async def get_env_hint(self):
        """前端提示用户：游戏需要的启动项环境变量"""
        return {
            "launchOptions": ENV_HINT,
            "launchTokens": LAUNCH_TOKENS,
            "layerManifest": LAYER_MANIFEST,
            "layerInstalled": layer_installed(),
        }

    async def enable_launch(self):
        result = set_launch_options(True)
        payload = await self._status()
        payload.update(result)
        return payload

    async def disable_launch(self):
        result = set_launch_options(False)
        payload = await self._status()
        payload.update(result)
        return payload

    async def set_launch_for_game(self, appid):
        result = set_launch_options(True, only_appid=str(appid))
        payload = await self._status()
        payload.update(result)
        return payload

    async def _main(self):
        logger.info("framegen plugin loaded")

    async def _unload(self):
        # 卸载插件不自动停 sidecar，避免打断正在玩的游戏
        pass
