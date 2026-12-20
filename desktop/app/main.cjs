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
    window.webContents.send("desktop:state", view, icon.resize({ width: 96 }).toDataURL());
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
    if (!["local", "share"].includes(update.mode)) return;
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
  if (closing || confirming || view.state !== "ready" || view.mode === mode) return;
  confirming = true;
  try {
    const sharing = mode === "share";
    const result = await dialog.showMessageBox(window, {
      type: "question", buttons: [sharing ? "Connect to Holochain" : "Disconnect Holochain", "Cancel"],
      defaultId: 1, cancelId: 1, title: name,
      message: sharing ? "Join the Velveteen network?" : "Disconnect from other participants?",
      detail: (sharing
        ? "This publishes a signed public profile. While connected, this computer can store and serve copies of expert shards through Holochain, even when training is off. Training can share signed models and expert shards that reveal earlier local learning. Chat stays on this computer."
        : "The desktop peer and its conductor will stop. Previously shared records stay public. Starting training again still checks the approved book mirror.")
        + "\n\nThis closes the current conversation and stops training. Your model and learning history are kept. Training stays off until you start it again.",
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
    if (origin && content.getURL() === origin + "/") content.insertCSS(styles).catch(() => {});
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
      if (action === "switch") switchMode(view.mode === "share" ? "local" : "share");
      return;
    }
    if (action === "quit") return stop();
    if (view.state !== "error" && !(view.mode === "share" && action === "local")) return;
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
