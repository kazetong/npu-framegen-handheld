const manifest = { name: "NPU 插帧" };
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
const enableLaunch = () => call("enable_launch");
const disableLaunch = () => call("disable_launch");

const BUDGET_60 = 16.67;
const BUDGET_120 = 8.33;

function Row({ label, value, dim }) {
    return h(DFL.PanelSectionRow, null,
        h("div", {
            style: { display: "flex", justifyContent: "space-between", width: "100%", opacity: dim ? 0.6 : 1, fontSize: "13px" },
        },
            h("span", null, label),
            h("span", { style: { fontWeight: 600 } }, value)));
}

function Button({ children, onClick, disabled }) {
    return h(DFL.PanelSectionRow, null,
        h(DFL.ButtonItem, { onClick, disabled, layout: "below" }, children));
}

function Content() {
    const [status, setStatus] = R.useState(null);
    const [hint, setHint] = R.useState(null);
    const [busy, setBusy] = R.useState(false);

    const refresh = async () => {
        try {
            const data = await getStatus();
            setStatus(data);
        }
        catch (error) {
            toaster.toast({ title: "插帧", body: String(error && error.message ? error.message : error) });
        }
    };

    R.useEffect(() => {
        let alive = true;
        const poll = async () => {
            if (!alive) return;
            await refresh();
        };
        poll();
        getEnvHint().then((data) => { if (alive) setHint(data); }).catch(() => {});
        const timer = setInterval(poll, 2000);
        return () => { alive = false; clearInterval(timer); };
    }, []);

    const run = async (fn, okText) => {
        if (busy) return;
        setBusy(true);
        try {
            const data = await fn();
            if (data && data.running !== undefined) setStatus(data);
            else await refresh();
            if (okText) toaster.toast({ title: "插帧", body: okText(data) });
        }
        catch (error) {
            toaster.toast({ title: "操作失败", body: String(error && error.message ? error.message : error) });
        }
        finally {
            setBusy(false);
        }
    };

    const running = status && status.running;
    const stats = (status && status.stats) || {};
    const layerInstalled = status && status.layerInstalled;
    const velaActive = status && status.velaNpuActive;
    const missingSocket = (status && status.launchMissingSocket) || 0;
    const lsfgConflict = (status && status.lsfgConflict) || 0;
    const launchEnabled = (status && status.launchEnabled) || 0;

    const sections = [];

    sections.push(h(DFL.PanelSection, { title: "状态" },
        Row({ label: "NPU 服务", value: running ? "运行中" : "已停止" }),
        Row({ label: "Vulkan 层", value: layerInstalled ? "已安装" : "未安装", dim: !layerInstalled }),
        Row({
            label: "FSR4 服务",
            value: velaActive ? (running ? "冲突中" : "运行中（插帧会暂停它）") : "已暂停（NPU 给插帧用）",
            dim: !velaActive,
        }),
        running && stats.frames !== undefined ? Row({ label: "已处理", value: `${stats.frames} 帧` }) : null,
        running && stats.dropped !== undefined && stats.dropped > 0
            ? Row({ label: "丢弃", value: `${stats.dropped} 帧`, dim: true }) : null));

    if (running && stats.totalMs !== undefined) {
        const total = Number(stats.totalMs) || 0;
        const budgetOk60 = total <= BUDGET_60;
        const budgetOk120 = total <= BUDGET_120;
        sections.push(h(DFL.PanelSection, { title: "耗时" },
            Row({ label: "量化", value: `${stats.quantMs} ms`, dim: true }),
            Row({ label: "NPU 光流", value: `${stats.inferMs} ms` }),
            Row({ label: "GPU 合成", value: `${stats.fuseMs} ms`, dim: true }),
            Row({ label: "输出拷贝", value: `${stats.copyMs} ms`, dim: true }),
            Row({ label: "合计", value: `${stats.totalMs} ms` }),
            Row({
                label: "预算",
                value: budgetOk120 ? "可 120Hz 插帧" : budgetOk60 ? "可 60Hz 插帧（30→60）" : "超出 60Hz 预算",
                dim: !budgetOk60,
            })));
    }

    sections.push(h(DFL.PanelSection, { title: "服务" },
        Button({
            children: running ? "停止插帧服务" : "启动插帧服务",
            disabled: busy,
            onClick: () => run(toggleSidecar, (d) => {
                if (d && d.running) {
                    return d.velaStopped ? "已启动（FSR4 已暂停）" : "NPU 插帧已启动";
                }
                return d && d.velaRestored ? "已停止（FSR4 已恢复）" : "已停止";
            }),
        })));

    const warnings = [];
    if (missingSocket > 0) {
        warnings.push(`有 ${missingSocket} 个启动项缺少 socket 变量，请用「全部关闭」再「全部开启」重写`);
    }
    if (lsfgConflict > 0 && launchEnabled > 0) {
        warnings.push("检测到小黄鸭(LFG)启动项，同时插帧会双重插帧，请只留一个");
    }
    if (warnings.length > 0) {
        sections.push(h(DFL.PanelSection, { title: "注意" },
            warnings.map((text, index) => h(DFL.PanelSectionRow, { key: index },
                h("div", { style: { fontSize: 12, lineHeight: 1.5, color: "#ffb04d" } }, text)))));
    }

    sections.push(h(DFL.PanelSection, { title: "启动项" },
        Button({
            children: "全部开启（谨慎）",
            disabled: busy,
            onClick: () => run(enableLaunch, (d) => `已写入 ${d && d.changed !== undefined ? d.changed : 0} 个游戏`),
        }),
        Button({ children: "全部关闭", disabled: busy, onClick: () => run(disableLaunch, () => "已移除启动项") }),
        hint ? h(DFL.PanelSectionRow, null,
            h("div", { style: { fontSize: 12, lineHeight: 1.5, opacity: 0.85 } },
                "1. 先退出 Steam，只给要玩的游戏加启动项，别一次全开：每个带插帧层的进程都会额外吃内存，叠多了会 OOM\n" +
                "2. 启动上面的插帧服务（会暂停 FSR4 服务，停止后自动恢复）\n" +
                "3. 进游戏生效；手动填：" + hint.launchOptions)) : null));

    return h("div", null, ...sections);
}

const ICON = h("svg", {
    xmlns: "http://www.w3.org/2000/svg", width: "24", height: "24",
    viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    strokeWidth: "2", strokeLinecap: "round", strokeLinejoin: "round",
},
    h("rect", { x: "2", y: "6", width: "14", height: "12", rx: "2" }),
    h("path", { d: "M18 10l4-2v8l-4-2" }),
    h("path", { d: "M7 10l-2 2 2 2" }),
    h("path", { d: "M11 10l2 2-2 2" }));

let plugin = null;
const definePlugin = (fn) => (...args) => {
    if (!plugin) plugin = fn(...args);
    return plugin;
};

const index = definePlugin(() => ({
    name: "NPU 插帧",
    content: h(Content),
    icon: ICON,
    alwaysRender: true,
}));

export default index;
