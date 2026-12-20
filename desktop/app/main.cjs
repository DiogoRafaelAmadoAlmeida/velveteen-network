"use strict";

const { app, BrowserWindow, dialog, ipcMain, Menu, nativeImage, session } = require("electron");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const readline = require("node:readline");
const { pathToFileURL } = require("node:url");

const name = "Velveteen Network";
const smoke = process.argv.includes("--desktop-smoke-test");
app.setName(name);
app.enableSandbox();
const profile = smoke ? fs.mkdtempSync(path.join(os.tmpdir(), "Velveteen test "))
                      : path.join(app.getPath("appData"), name);
fs.mkdirSync(profile, { recursive: true, mode: 0o700 });
app.setPath("userData", profile);
const payload = path.join(process.resourcesPath, "payload");
const splash = pathToFileURL(path.join(__dirname, "start.html")).href;
const localFiles = new Set(["start.html", "start.css", "icon.png"].map(
  file => pathToFileURL(path.join(__dirname, file)).href
));
let window, backend, origin, icon, watchdog;
let closing = false, confirming = false;
let view = { state: "starting", mode: "local", message: "Preparing your local workspace…" };

function command(action) {
  if (backend?.stdin.writable) backend.stdin.write(JSON.stringify({ command: action }) + "\n");
}

function finish(code) {
  clearTimeout(watchdog);
  closing = true;
  app.exit(code);
}

function stop(code = 0) {
  if (closing) return;
  closing = true;
  clearTimeout(watchdog);
  window?.hide();
  if (!backend) return finish(code);
  const child = backend;
  child.once("exit", () => finish(code));
  command("quit");
  child.stdin.end();
  // Only signal the child this app launched. Never search for other servers.
  const timeout = setTimeout(() => child.kill("SIGTERM"), 40000);
  child.once("exit", () => clearTimeout(timeout));
}

function showState() {
  if (closing || !window || window.isDestroyed()) return;
  const url = window.webContents.getURL();
  if (url === splash || url === origin + "/") {
    window.webContents.send("desktop:state", { ...view, version: app.getVersion() },
      icon.resize({ width: 96 }).toDataURL());
  }
}

function loading(update) {
  if (closing) return;
  view = update;
  origin = undefined;
  if (window.webContents.getURL() === splash) showState();
  else window.loadURL(splash).catch(() => { if (!closing) stop(1); });
}

function fail(message) {
  if (closing) return;
  if (smoke) {
    console.error("Desktop smoke failed:", message);
    return stop(1);
  }
  loading({ state: "error", mode: view.mode, message });
}

async function ready(update) {
  if (closing) return;
  const url = new URL(update.url);
  if (url.protocol !== "http:" || url.hostname !== "127.0.0.1" ||
      !url.port || url.href !== url.origin + "/" || Number(url.port) < 1024) {
    throw new Error("Invalid local service address");
  }
  origin = url.origin;
  view = update;
  await window.loadURL(url.href);
  if (smoke) {
    const run = require("./smoke.cjs");
    await run(window);
    console.log("VELVETEEN_DESKTOP_OK", process.platform, process.arch, app.getVersion());
    stop();
  }
}

function launch() {
  const env = {
    PATH: [path.join(payload, "bin"), path.join(payload, "python/bin"), "/usr/bin", "/bin", "/usr/sbin", "/sbin"].join(":"),
    PYTHONPATH: path.join(payload, "src"), PYTHONNOUSERSITE: "1", PYTHONDONTWRITEBYTECODE: "1",
    PYTHONUTF8: "1", OMP_NUM_THREADS: "2", OPENBLAS_NUM_THREADS: "2", MKL_NUM_THREADS: "2",
  };
  for (const key of ["HOME", "USER", "TMPDIR", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "SSL_CERT_FILE"]) {
    if (process.env[key]) env[key] = process.env[key];
  }
  const child = spawn(path.join(payload, "python/bin/python3.12"),
    ["-B", "-s", "-u", path.join(payload, "runtime.py"), "--data-dir", path.join(profile, "workspace")],
    { cwd: profile, env, stdio: ["pipe", "pipe", "ignore"] });
  backend = child;
  child.stdin.on("error", () => {}); // The exit handler handles a closed pipe.
  child.on("error", () => {
    backend = undefined;
    fail("The bundled runtime could not open. Check that the full app is installed.");
  });
  child.on("exit", () => {
    backend = undefined;
    if (!closing && view.state !== "error") fail("The local service stopped. Your saved checkpoints are still on disk.");
  });
  readline.createInterface({ input: child.stdout }).on("line", line => {
    if (closing || child !== backend) return;
    let update;
    try { update = JSON.parse(line); } catch { return; }
    if (!["local", "share", "parallel"].includes(update.mode)) return;
    if (update.state === "ready") {
      ready(update).catch(error => {
        if (smoke) console.error(error.message);
        fail("Could not display the local dashboard. Try opening it again.");
      });
    } else if (update.state === "starting") loading(update);
    else if (update.state === "error") fail(update.message);
  });
}

async function switchMode(mode) {
  // The packaged window smoke test is offline with respect to Holochain.
  if (smoke || closing || confirming || view.state !== "ready" || view.mode === mode) return;
  confirming = true;
  try {
    const distributed = mode === "parallel";
    const prompt = {
      parallel: {
        button: "Open online chat",
        message: "Contribute to the shared model?",
        detail: "This publishes a separate signed public profile on Holochain. Velveteen automatically finds participants and shares your processor, memory and disk space to run and train one model while connected."
          + "\n\nUse public text only. Participants exchange weights, activations and gradients that may reveal prompts or training text. Other computers may keep copies after you disconnect."
          + "\n\nThis computer downloads books from Project Gutenberg only if you choose Train. Stopping your book reader still allows computation for others. Return to local mode to stop contributing.",
      },
      share: {
        button: "Connect to Holochain",
        message: "Connect to share model updates?",
        detail: "This publishes a signed public profile. While connected, this computer can store and share copies of model components through Holochain, even when training is off. Training can share signed models and components that reveal earlier local learning. Chat stays on this computer.",
      },
      local: {
        button: view.mode === "parallel" ? "Return to local mode" : "Disconnect Holochain",
        message: "Disconnect from other participants?",
        detail: "This stops your network connection and any work for other participants. Published records stay public and other participants may keep previously shared data. Private local chat uses the model saved on this computer.",
      },
    }[mode];
    const result = await dialog.showMessageBox(window, {
      type: distributed ? "warning" : "question", buttons: [prompt.button, "Cancel"],
      defaultId: 1, cancelId: 1, title: name, message: prompt.message,
      detail: prompt.detail + "\n\nSwitching closes this conversation and stops your current training. Your saved models and history are kept."
        + (distributed ? "" : " Your own training stays off until you start it."),
    });
    if (result.response === 0 && !closing && view.state === "ready") {
      loading({ state: "starting", mode, message: "Saving your workspace…" });
      command(mode);
    }
  } finally { confirming = false; }
}

function trusted(event) {
  if (closing || event.sender !== window.webContents || event.senderFrame !== window.webContents.mainFrame) return false;
  const url = event.senderFrame.url;
  return url === splash || url === origin + "/";
}

function start() {
  icon = nativeImage.createFromPath(path.join(__dirname, "icon.png"));
  if (icon.isEmpty()) throw new Error("Missing desktop icon");
  if (process.platform === "darwin") app.dock.setIcon(icon);
  const isolated = session.fromPartition("velveteen-desktop");
  isolated.setPermissionRequestHandler((_contents, _permission, done) => done(false));
  isolated.setPermissionCheckHandler(() => false);
  isolated.on("will-download", event => event.preventDefault());
  isolated.webRequest.onBeforeRequest((details, done) => {
    const allowed = localFiles.has(details.url) ||
      (origin && new URL(details.url).origin === origin) || details.url.startsWith("data:image/");
    done({ cancel: !allowed });
  });
  window = new BrowserWindow({
    title: name, width: 1260, height: 900, minWidth: 820, minHeight: 610, show: false,
    icon, backgroundColor: "#f5f7fb", autoHideMenuBar: true,
    webPreferences: { session: isolated, preload: path.join(__dirname, "preload.cjs"),
      nodeIntegration: false, contextIsolation: true, sandbox: true, webSecurity: true,
      devTools: false, spellcheck: false, webviewTag: false },
  });
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === "darwin" ? [{ role: "appMenu" }] : []),
    { label: "Workspace", submenu: [
      { label: "Online chat · Distributed model…", click: () => switchMode("parallel") },
      { label: "Connect to Holochain…", click: () => switchMode("share") },
      { label: "Disconnect Holochain…", click: () => switchMode("local") },
      { type: "separator" }, { role: "quit" },
    ] },
    { role: "editMenu" },
    { label: "View", submenu: [{ role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }] },
  ]));
  const content = window.webContents;
  const styles = fs.readFileSync(path.join(__dirname, "workspace.css"), "utf8");
  content.on("dom-ready", () => {
    if (view.mode !== "parallel" && origin && content.getURL() === origin + "/") {
      content.insertCSS(styles).catch(() => {});
    }
  });
  content.setWindowOpenHandler(() => ({ action: "deny" }));
  for (const event of ["will-navigate", "will-redirect", "will-attach-webview"]) {
    content.on(event, e => e.preventDefault());
  }
  content.on("page-title-updated", event => event.preventDefault());
  content.on("render-process-gone", () => fail("The app window closed unexpectedly. Reopen your workspace."));
  window.once("ready-to-show", () => { if (!closing) window.show(); });
  window.on("close", event => { if (!closing) { event.preventDefault(); stop(); } });
  ipcMain.on("desktop:loaded", event => { if (trusted(event)) showState(); });
  ipcMain.on("desktop:action", (event, action) => {
    if (!trusted(event)) return;
    if (event.senderFrame.url !== splash) {
      if (action === "switch") switchMode(view.mode === "local" ? "share" : "local");
      if (action === "parallel") switchMode("parallel");
      return;
    }
    if (action === "quit") return stop();
    if (view.state !== "error" && !(view.mode !== "local" && action === "local")) return;
    if (action !== "retry" && action !== "local") return;
    const mode = action === "local" || !backend ? "local" : view.mode;
    loading({ state: "starting", mode, message: "Opening your workspace…" });
    if (backend) command(mode);
    else launch();
  });
  if (smoke) {
    watchdog = setTimeout(() => fail("Desktop discovery test timed out."), 320000);
  }
  window.loadURL(splash).then(() => { if (!closing) launch(); })
    .catch(() => fail("Could not open the start screen."));
}

if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("second-instance", () => {
    if (window && !closing) { if (window.isMinimized()) window.restore(); window.show(); window.focus(); }
  });
  app.on("before-quit", event => { if (!closing) { event.preventDefault(); stop(); } });
  app.whenReady().then(start).catch(error => { console.error(error.message); stop(1); });
}
