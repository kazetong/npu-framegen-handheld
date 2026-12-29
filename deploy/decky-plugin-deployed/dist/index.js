const manifest = { name: "NPU \u63d2\u5e27" };
const API_VERSION = 2;
const internalAPIConnection = window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit;
let api;
try {
    api = internalAPIConnection.connect(API_VERSION, manifest.name);
}
catch {
    api = internalAPIConnection.connect(1, manifest.name);
}
const call = api.call;
const toaster = api.toaster;

const R = window.SP_REACT;
const DFL = window.DFL;
const h = R.createElement;

const getStatus = () => call("get_status");
const toggleSidecar = () => call("toggle");
const getEnvHint = () => call("get_env_hint");
const listGames = () => call("list_games", 12);
const enableAll = () => call("enable_launch");
const disableAll = () => call("disable_launch");

const C_GREEN = "#4ade80";
const C_AMBER = "#fbbf24";
const C_GREY = "#94a3b8";
const C_BLUE = "#38bdf8";

const CSS = ".ffg-card{background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.09);" +
    "border-radius:10px;padding:9px 11px;margin-bottom:7px;}" +
    ".ffg-row{display:flex;justify-content:space-between;align-items:center;font-size:13px;padding:3px 0;}" +
    ".ffg-num{font-size:19px;font-weight:800;color:#fff;}" +
    ".ffg-lab{font-size:10.5px;color:" + C_GREY + ";margin-top:1px;}" +
    ".ffg-hint{font-size:11.5px;line-height:1.55;color:#cbd5e1;}";

function kids(children) {
    return children.flat(Infinity).filter((c) => c !== undefined && c !== null);
}

function Dot({ color }) {
    return h("span", {
        style: {
            width: 10, height: 10, borderRadius: "50%", background: color,
            display: "inline-block", boxShadow: "0 0 8px " + color, flexShrink: 0,
        },
    });
}

function Stat({ value, label }) {
    return h("div", { style: { flex: 1, textAlign: "center" } },
        h("div", { className: "ffg-num" }, value),
        h("div", { className: "ffg-lab" }, label));
}

function Check({ label, ok, detail }) {
    return h("div", { className: "ffg-row" },
        h("span", { style: { color: C_GREY } }, label),
        h("span", { style: { color: ok ? C_GREEN : C_AMBER, fontWeight: 600 } },
            (ok ? "\u2713 " : "\u2717 ") + detail));
}

function card(key, ...children) {
    return h(DFL.PanelSectionRow, { key },
        h("div", { className: "ffg-card", style: { width: "100%" } }, ...kids(children)));
}

function section(key, title, ...children) {
    return h(DFL.PanelSection, { key, title }, ...kids(children));
}

function Btn({ children, onClick, disabled }) {
    return h(DFL.PanelSectionRow, null,
        h(DFL.ButtonItem, { onClick, disabled, layout: "below" }, children));
}

function runningAppId() {
    try {
        const g = window.SteamClient && window.SteamClient.Game;
        if (g && typeof g.GetRunningAppID === "function") {
            const id = g.GetRunningAppID();
            if (id) return Number(id);
        }
    }
    catch (e) { }
    return 0;
}

function Content() {
    const [status, setStatus] = R.useState(null);
    const [hint, setHint] = R.useState(null);
    const [busy, setBusy] = R.useState(false);
    const [games, setGames] = R.useState([]);
    const [rate, setRate] = R.useState(0);
    const prev = R.useRef({ frames: 0, t: 0 });

    const fail = (e) => toaster.toast({ title: "\u63d2\u5e27", body: String(e && e.message ? e.message : e) });
    const ok = (b) => toaster.toast({ title: "\u63d2\u5e27", body: b });

    const refresh = async () => {
        try {
            const data = await getStatus();
            setStatus(data);
            const frames = Number((data && data.stats && data.stats.frames) || 0);
            const now = Date.now();
            const p = prev.current;
            if (p.t && now - p.t < 6000 && frames >= p.frames) {
                setRate((frames - p.frames) / ((now - p.t) / 1000));
            }
            prev.current = { frames, t: now };
        }
        catch (e) {
            fail(e);
        }
    };

    R.useEffect(() => {
        let alive = true;
        const poll = async () => {
            if (!alive) return;
            await refresh();
            try {
                const gl = await listGames();
                if (alive) setGames((gl && gl.games) || []);
            }
            catch (e) { }
        };
        poll();
        getEnvHint().then((d) => { if (alive) setHint(d); }).catch(() => { });
        const timer = setInterval(poll, 2000);
        return () => { alive = false; clearInterval(timer); };
    }, []);

    const run = async (fn, okText) => {
        if (busy) return;
        setBusy(true);
        try {
            const data = await fn();
            await refresh();
            if (okText) ok(okText(data));
        }
        catch (e) { fail(e); }
        finally { setBusy(false); }
    };

    const tokens = (hint && hint.launchTokens) || [];
    // \u51b2\u7a81\u63d2\u4ef6\u7684\u542f\u52a8\u9879\u524d\u7f00\uff1aVela NPU \u4e09\u4e2a\u5c42 + LSFG-VK \u63d2\u5e27\u5c42
    const CONFLICT_PREFIXES = ["VELA_", "ENABLE_LSFGVK", "DISABLE_VELA_", "DISABLE_LSFGVK"];
    const isConflictToken = (t) => CONFLICT_PREFIXES.some((p) => t.startsWith(p));
    const conflictedGames = games.filter((g) => g.enabled &&
        (g.options || "").split(/\s+/).some((t) => t && isConflictToken(t)));
    const running = !!(status && status.running);
    const stats = (status && status.stats) || {};
    const connected = Number((status && status.sockConnected) || 0);
    const frames = Number(stats.frames || 0);
    const totalMs = Number(stats.totalMs || 0);
    const live = running && connected > 0 && rate > 1;
    const budgetOk60 = totalMs > 0 && totalMs <= 16.67;
    const appid = runningAppId();

    const toggleGame = async (g) => {
        if (busy) return;
        if (!tokens.length) { fail(new Error("\u542f\u52a8\u9879\u6a21\u677f\u672a\u52a0\u8f7d\uff0c\u7a0d\u540e\u518d\u8bd5")); return; }
        setBusy(true);
        try {
            const keys = tokens.map((t) => t.split("=")[0] + "=");
            let parts = (g.options || "").split(/\s+/)
                .filter((t) => t && !keys.some((k) => t.startsWith(k)));
            // \u542f\u7528\u65f6\u81ea\u52a8\u5265\u6389\u51b2\u7a81\u63d2\u4ef6\u7684 token\uff08Vela / LSFG\uff09
            if (!g.enabled) parts = tokens.concat(parts.filter((t) => !isConflictToken(t)));
            if (!parts.includes("%command%")) parts.push("%command%");
            await Promise.race([
                window.SteamClient.Apps.SetAppLaunchOptions(Number(g.appid), parts.join(" ")),
                new Promise((r) => setTimeout(r, 3000)),
            ]);
            ok((g.enabled ? "\u5df2\u5173\u95ed\uff1a" : "\u5df2\u542f\u7528\uff1a") + g.name +
                "\uff08\u91cd\u542f\u6e38\u620f\u751f\u6548\uff09");
            const gl = await listGames();
            setGames((gl && gl.games) || []);
        }
        catch (e) { fail(e); }
        finally { setBusy(false); }
    };

    // \u4e00\u952e\u6e05\u7406\uff1a\u628a\u6240\u6709\u5df2\u542f\u7528\u6e38\u620f\u7684\u542f\u52a8\u9879\u91cd\u5199\u6210\u300c\u53ea\u6709\u63d2\u5e27 token + \u51b2\u7a81\u5c42\u7981\u7528 env\u300d
    const cleanConflicts = async () => {
        if (busy) return;
        if (!tokens.length) { fail(new Error("\u542f\u52a8\u9879\u6a21\u677f\u672a\u52a0\u8f7d\uff0c\u7a0d\u540e\u518d\u8bd5")); return; }
        setBusy(true);
        let n = 0;
        try {
            const gl = await listGames();
            const list = (gl && gl.games) || [];
            const keys = tokens.map((t) => t.split("=")[0] + "=");
            for (const g of list) {
                if (!g.enabled) continue;
                let parts = (g.options || "").split(/\s+/)
                    .filter((t) => t && !keys.some((k) => t.startsWith(k)))
                    .filter((t) => !isConflictToken(t));
                parts = tokens.concat(parts);
                if (!parts.includes("%command%")) parts.push("%command%");
                await Promise.race([
                    window.SteamClient.Apps.SetAppLaunchOptions(Number(g.appid), parts.join(" ")),
                    new Promise((r) => setTimeout(r, 3000)),
                ]);
                n++;
            }
            ok("\u5df2\u6e05\u7406 " + n + " \u4e2a\u6e38\u620f\u7684\u51b2\u7a81\u542f\u52a8\u9879\uff08\u91cd\u542f\u6e38\u620f\u751f\u6548\uff09");
            const gl2 = await listGames();
            setGames((gl2 && gl2.games) || []);
        }
        catch (e) { fail(e); }
        finally { setBusy(false); }
    };

    const pr = (status && status.present) || {};
    const outFps = Number(pr.outFps || 0);
    const gameFps = Number(pr.gameFps || 0);
    const fgFps = Number(pr.fgFps || 0);
    let color = C_GREY;
    let title = "\u672a\u542f\u7528";
    let sub = "\u7ed9\u8981\u73a9\u7684\u6e38\u620f\u70b9\u300c\u542f\u7528\u300d\uff0c\u91cd\u542f\u6e38\u620f\u751f\u6548";
    if (live) {
        color = C_GREEN;
        title = "\u6b63\u5728\u63d2\u5e27";
        sub = (outFps > 0
            ? "\u8f93\u51fa " + outFps.toFixed(0) + " fps\uff08\u6e38\u620f " + gameFps.toFixed(0) + " + \u63d2\u5e27 " + fgFps.toFixed(0) + "\uff09 \u00b7 "
            : "") + rate.toFixed(0) + " \u5e27/\u79d2\u751f\u6210 \u00b7 \u7d2f\u8ba1 " + frames +
            " \u5e27 \u00b7 \u5408\u8ba1 " + totalMs + " ms" + (budgetOk60 ? "\uff08\u53ef 60Hz\uff09" : "");
    }
    else if (running && connected > 0) {
        color = C_AMBER;
        title = "\u5df2\u8fde\u63a5\uff0c\u7b49\u5f85\u5e27";
        sub = "\u5c42\u5df2\u8fde\u4e0a sidecar\uff0c\u6e38\u620f\u8fd8\u6ca1\u9001\u5e27\uff08\u83dc\u5355/\u52a0\u8f7d\u4e2d\uff09";
    }
    else if (running) {
        color = C_BLUE;
        title = "\u670d\u52a1\u8fd0\u884c\u4e2d";
        sub = "\u7b49\u5f85\u6e38\u620f\u8fde\u63a5\uff1b\u6e38\u620f\u5fc5\u987b\u5e26\u542f\u52a8\u9879\u542f\u52a8";
    }

    const gameRows = games.slice(0, 8).map((g) => h(DFL.PanelSectionRow, { key: g.appid },
        h(DFL.ButtonItem, {
            onClick: () => toggleGame(g),
            disabled: busy,
            layout: "below",
        }, (g.enabled ? "[\u5df2\u5f00] " : "[\u672a\u5f00] ") + g.name +
            (g.enabled ? "  \u2192 \u70b9\u51fb\u5173\u95ed" : "  \u2192 \u70b9\u51fb\u542f\u7528"))));

    const sections = [];

    sections.push(section("head", "\u72b6\u6001",
        h(DFL.PanelSectionRow, null,
            h("div", { className: "ffg-card", style: { width: "100%" } },
                h("div", { style: { display: "flex", alignItems: "center", gap: 8 } },
                    h(Dot, { color }),
                    h("div", { style: { flex: 1, fontSize: 16, fontWeight: 800, color: "#fff" } }, title),
                    h("span", { style: { fontSize: 10.5, color: C_GREY, maxWidth: 130, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } },
                        appid ? ("AppID " + appid)
                            : (connected > 0 ? "\u6e38\u620f\u5df2\u8fde\u63a5" : "\u6ca1\u6709\u6e38\u620f\u5728\u8fd0\u884c"))),
                h("div", { style: { fontSize: 11.5, color: "#cbd5e1", marginTop: 4, lineHeight: 1.5 } }, sub)))));

    if (running && frames > 0) {
        sections.push(section("nums", "\u5b9e\u65f6",
            h(DFL.PanelSectionRow, null,
                h("div", { className: "ffg-card", style: { width: "100%", display: "flex" } },
                    h(Stat, { value: rate > 0 ? rate.toFixed(0) : "0", label: "\u5e27/\u79d2" }),
                    h(Stat, { value: String(stats.dropped || 0), label: "\u4e22\u5f03" }),
                    h(Stat, { value: String(stats.inferMs || 0), label: "\u5149\u6d41 ms" }),
                    h(Stat, { value: String(stats.totalMs || 0), label: "\u5408\u8ba1 ms" })))));
    }

    sections.push(section("games", "\u6e38\u620f\u542f\u52a8\u9879",
        card("gameshint", [h("div", { className: "ffg-hint" },
            "\u70b9\u300c\u542f\u7528\u300d\u5199\u5165\u542f\u52a8\u9879\u7136\u540e\u91cd\u542f\u6e38\u620f\u751f\u6548\u3002\u5217\u8868 = \u6700\u8fd1\u73a9\u8fc7\u7684\u6e38\u620f\u3002\u5f00\u63d2\u5e27\u65f6\u4f1a\u81ea\u52a8\u7981\u7528 Vela/LSFG \u5c42\u3002")]),
        conflictedGames.length ? card("conflictcard", [
            h("div", { style: { color: C_AMBER, fontSize: 11.5, lineHeight: 1.5 } },
                conflictedGames.length + " \u4e2a\u5df2\u542f\u7528\u6e38\u620f\u8fd8\u5e26 Vela/LSFG \u51b2\u7a81\u542f\u52a8\u9879\uff08\u4f1a\u62a2 NPU/GPU\uff09"),
            h(DFL.ButtonItem, { onClick: cleanConflicts, disabled: busy, layout: "below" },
                "\u4e00\u952e\u6e05\u7406\u51b2\u7a81\uff08" + conflictedGames.length + " \u4e2a\u6e38\u620f\uff09"),
        ]) : null,
        gameRows.length ? gameRows : card("nohint", [h("div", { className: "ffg-hint" }, "\u6ca1\u6709\u8bfb\u5230\u6e38\u620f\u8bb0\u5f55")])));

    sections.push(section("diag", "\u8bca\u65ad",
        card("diagcard", [
            h(Check, { label: "NPU \u670d\u52a1", ok: running, detail: running ? "\u8fd0\u884c\u4e2d" : "\u5df2\u505c\u6b62" }),
            h(Check, { label: "Vulkan \u5c42", ok: !!(status && status.layerInstalled), detail: status && status.layerInstalled ? "\u5df2\u5b89\u88c5" : "\u672a\u5b89\u88c5" }),
            h(Check, { label: "\u6e38\u620f\u8fde\u63a5", ok: connected > 0, detail: connected > 0 ? connected + " \u4e2a\u5ba2\u6237\u7aef" : "\u65e0" }),
            h(Check, {
                label: "FSR4 \u670d\u52a1",
                ok: !(status && status.velaNpuActive),
                detail: status && status.velaNpuActive
                    ? (running ? "\u51b2\u7a81\u4e2d\uff08\u62a2 NPU\uff09" : "\u8fd0\u884c\u4e2d\uff08\u542f\u52a8\u63d2\u5e27\u4f1a\u6682\u505c\u5b83\uff09")
                    : "\u5df2\u6682\u505c",
            }),
        ])));

    sections.push(section("svc", "\u670d\u52a1",
        Btn({
            children: running ? "\u505c\u6b62\u63d2\u5e27\u670d\u52a1" : "\u542f\u52a8\u63d2\u5e27\u670d\u52a1",
            disabled: busy,
            onClick: () => run(toggleSidecar, (d) => (d && d.running ? "\u63d2\u5e27\u670d\u52a1\u5df2\u542f\u52a8" : "\u63d2\u5e27\u670d\u52a1\u5df2\u505c\u6b62")),
        })));

    const adv = [];
    if (status && status.launchMissingSocket > 0) {
        adv.push(status.launchMissingSocket + " \u4e2a\u6e38\u620f\u7684\u542f\u52a8\u9879\u7f3a socket \u53d8\u91cf\uff0c\u7528\u300c\u5168\u90e8\u5f00\u542f\u300d\u91cd\u5199");
    }
    if (status && status.lsfgConflict > 0) {
        adv.push("\u68c0\u6d4b\u5230\u5c0f\u9ec4\u9e2d\u542f\u52a8\u9879\uff1a\u540c\u65f6\u5f00\u4f1a\u53cc\u91cd\u63d2\u5e27\u62a2 GPU\uff0c\u53ea\u7559\u4e00\u4e2a");
    }
    sections.push(section("adv", "\u9ad8\u7ea7",
        Btn({ children: "\u4e3a\u6240\u6709\u6e38\u620f\u542f\u7528\uff08\u8c28\u614e\uff09", disabled: busy, onClick: () => run(enableAll, () => "\u5df2\u6279\u91cf\u5199\u5165\uff0c\u91cd\u542f\u6e38\u620f\u751f\u6548") }),
        Btn({ children: "\u79fb\u9664\u6240\u6709\u6e38\u620f\u542f\u52a8\u9879", disabled: busy, onClick: () => run(disableAll, () => "\u5df2\u79fb\u9664") }),
        adv.length ? card("advwarn", adv.map((w, i) => h("div", { key: i, style: { color: C_AMBER, fontSize: 11.5, lineHeight: 1.5, marginBottom: 3 } }, "\u00b7 " + w))) : null,
        card("advhint", [h("div", { className: "ffg-hint" },
            "\u53ea\u7ed9\u8981\u73a9\u7684\u6e38\u620f\u5f00\uff1a\u6bcf\u4e2a\u5e26\u5c42\u7684\u8fdb\u7a0b\u90fd\u591a\u5403\u5185\u5b58\uff0c\u5168\u5f00\u4f1a OOM\u3002")])));

    return h("div", null, h("style", null, CSS), ...sections);
}

window.__FFG_UI_VERSION = "v5-conflict-block";

const ICON = h("svg", {
    xmlns: "http://www.w3.org/2000/svg", width: "24", height: "24",
    viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    strokeWidth: "2", strokeLinecap: "round", strokeLinejoin: "round",
},
    h("rect", { x: "2", y: 6, width: 14, height: 12, rx: 2 }),
    h("path", { d: "M18 10l4-2v8l-4-2" }),
    h("path", { d: "M7 10l-2 2 2 2" }),
    h("path", { d: "M11 10l2 2-2 2" }));

let plugin = null;
const definePlugin = (fn) => (...args) => {
    if (!plugin) plugin = fn(...args);
    return plugin;
};

const index = definePlugin(() => ({
    name: "NPU \u63d2\u5e27",
    content: h(Content),
    icon: ICON,
    alwaysRender: true,
}));

export default index;
