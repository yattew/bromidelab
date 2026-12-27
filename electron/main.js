"use strict";

const { app, BrowserWindow, Menu, dialog, ipcMain, session } = require("electron");
const { execFile, spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const os = require("os");
const path = require("path");

function readAppVersion() {
  if (process.env.BROMIDELAB_VERSION && process.env.BROMIDELAB_VERSION.trim()) {
    return process.env.BROMIDELAB_VERSION.trim();
  }
  const candidates = [
    path.resolve(__dirname, "..", "VERSION"),
    path.resolve(__dirname, "..", "..", "VERSION"),
  ];
  for (const p of candidates) {
    try {
      const val = fs.readFileSync(p, "utf8").trim();
      if (val) return val;
    } catch {
      // ignore missing file
    }
  }
  return "v0.2-beta";
}

const APP_VERSION = readAppVersion();
const ICON_PNG = path.join(__dirname, "assets", "icon.png");
const HAS_ICON_PNG = fs.existsSync(ICON_PNG);

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.exit(0);
  return;
}

const HEALTH_TIMEOUT_MS = 800;
const INITIAL_SETTINGS_TIMEOUT_MS = 600;
const STARTUP_TIMEOUT_MS = 90_000;
const POLL_INTERVAL_MS = 250;
const MIN_SPLASH_MS = 1000;
const SIGKILL_GRACE_MS = 4000;
const PGID_POLL_MS = 100;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);

const BLUR_TYPES = [
  "under-window",
  "hud",
  "sidebar",
  "popover",
  "fullscreen-ui",
  "header",
  "menu",
  "acrylic",
  "mica",
  "tabbed",
];
const MACOS_VIBRANCY_MATERIALS = new Set([
  "under-window",
  "hud",
  "sidebar",
  "popover",
  "fullscreen-ui",
  "header",
  "menu",
]);
const WINDOWS_BACKGROUND_MATERIALS = new Set(["acrylic", "mica", "tabbed"]);

function isWin11MaterialSupported() {
  if (process.platform !== "win32") return false;
  const parts = String(os.release() || "").split(".");
  const build = Number.parseInt(parts[2] || "0", 10);
  return Number.isInteger(build) && build >= 22621;
}

let splashWin = null;
let mainWin = null;
let pyProc = null;
let lastBackendPgid = null;
let ownsBackend = false;
let splashShownAt = 0;
let splashReady = false;
let latestSplashStatus = null;
let isQuitting = false;
let shutdownInProgress = false;
let shutdownDone = false;
let isReopening = false;
let pendingStopPromise = null;
let pendingRestartPromise = null;
let pendingForwardedSource = null;
let windowAllClosedSeq = 0;
let backendCrashListener = null;
let currentAppearance = {
  transparentMode: false,
  blurEnabled: true,
  blurRadius: 16,
  blurType: "under-window",
};

function getCliArg(name, argv = process.argv) {
  const prefix = `--${name}=`;
  for (let i = 1; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg.startsWith(prefix)) return arg.slice(prefix.length);
    if (arg === `--${name}` && i + 1 < argv.length && !argv[i + 1].startsWith("--")) {
      return argv[i + 1];
    }
  }
  return undefined;
}

function parseOptions() {
  const host = "127.0.0.1";
  const rawPort = String(getCliArg("port") || process.env.BROMIDELAB_PORT || "8765").trim();
  if (!/^\d+$/.test(rawPort)) {
    throw new Error(`Invalid port value: ${rawPort}`);
  }
  const port = Number.parseInt(rawPort, 10);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid port value: ${rawPort}`);
  }

  const uiUrl = getCliArg("ui-url") || process.env.BROMIDELAB_UI_URL || `http://${host}:${port}/`;
  const parsedUrl = new URL(uiUrl);
  if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
    throw new Error(`Unsupported UI URL protocol: ${parsedUrl.protocol}`);
  }
  if (!LOOPBACK_HOSTS.has(parsedUrl.hostname.toLowerCase())) {
    throw new Error(
      `UI URL must use a loopback host (127.0.0.1, localhost, or [::1]), got: ${parsedUrl.hostname}`
    );
  }

  const rawSource = getCliArg("source") || process.env.BROMIDELAB_SOURCE || "";
  const sourceDir = rawSource.trim() || null;
  const devMode = process.argv.includes("--dev") || process.env.BROMIDELAB_DEV === "1";
  const explicitCdp = getCliArg("cdp-port") || process.env.BROMIDELAB_CDP_PORT;
  const rawCdp = explicitCdp !== undefined ? explicitCdp : devMode ? "9222" : "0";
  const cdpPort = String(rawCdp).trim() || "0";
  if (cdpPort !== "0") {
    const cdpNum = /^\d+$/.test(cdpPort) ? Number.parseInt(cdpPort, 10) : NaN;
    if (!Number.isInteger(cdpNum) || cdpNum < 1 || cdpNum > 65535) {
      throw new Error(`Invalid CDP port value: ${cdpPort}`);
    }
  }

  return {
    host,
    port,
    uiUrl,
    uiOrigin: parsedUrl.origin,
    uiPathname: parsedUrl.pathname || "/",
    sourceDir,
    devMode,
    cdpPort,
  };
}

let options = null;
let optionError = null;
try {
  options = parseOptions();
} catch (err) {
  optionError = err;
}

const cdpPortForSwitch = options?.cdpPort ?? "0";

const hasCdpSwitch =
  app.commandLine.hasSwitch("remote-debugging-port") ||
  process.argv.some((a) => a === "--remote-debugging-port" || a.startsWith("--remote-debugging-port="));

if (!hasCdpSwitch && cdpPortForSwitch !== "0") {
  app.commandLine.appendSwitch("remote-debugging-port", String(cdpPortForSwitch));
  app.commandLine.appendSwitch("remote-debugging-address", "127.0.0.1");
}

app.setName("BromideLab");
if (process.platform === "win32" && typeof app.setAppUserModelId === "function") {
  app.setAppUserModelId("com.bromidelab.desktop");
}
if (typeof app.setAboutPanelOptions === "function") {
  app.setAboutPanelOptions({
    applicationName: "BromideLab",
    applicationVersion: APP_VERSION,
    copyright: "Photochemical RAW & Film Simulation Darkroom · MIT-CC v1.0",
  });
}

function sendSplash(message, progress = null) {
  latestSplashStatus = { message, progress };
  if (!splashWin || splashWin.isDestroyed()) return;
  const wc = splashWin.webContents;
  if (!wc || wc.isDestroyed() || !splashReady) return;
  wc.send("splash:status", latestSplashStatus);
}

function createSplashWindow() {
  splashReady = false;
  splashShownAt = Date.now();

  const win = new BrowserWindow({
    width: 480,
    height: 320,
    frame: false,
    center: true,
    resizable: false,
    backgroundColor: "#0f0f0e",
    ...(HAS_ICON_PNG ? { icon: ICON_PNG } : {}),
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "splash-preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  win.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {});
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (event) => {
    event.preventDefault();
  });

  win.webContents.once("did-finish-load", () => {
    splashReady = true;
    if (latestSplashStatus && !win.isDestroyed()) {
      win.webContents.send("splash:status", latestSplashStatus);
    }
  });

  win.once("ready-to-show", () => {
    splashShownAt = Date.now();
    if (!win.isDestroyed()) {
      win.show();
    }
  });

  win.on("closed", () => {
    splashReady = false;
    if (splashWin === win) splashWin = null;
  });

  win.loadFile(path.join(__dirname, "splash.html")).catch(() => {
    // Ignore load failure if window is closing
  });

  splashWin = win;
  return win;
}

function probeHealth(url) {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      resolve(ok);
    };

    const req = http.get(url, (res) => {
      if (res.statusCode !== 200) {
        res.resume();
        finish(false);
        return;
      }
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (chunk) => {
        body += chunk;
        if (body.length > 65536) {
          req.destroy();
          finish(false);
        }
      });
      res.on("end", () => {
        try {
          const data = JSON.parse(body);
          finish(
            Boolean(
              data &&
                data.ok === true &&
                (data.product === "BromideLab" ||
                  (typeof data.version === "string" &&
                    (data.version.startsWith("v0.") || data.version.startsWith("5."))))
            )
          );
        } catch {
          finish(false);
        }
      });
    });

    req.setTimeout(HEALTH_TIMEOUT_MS, () => {
      req.destroy();
      finish(false);
    });
    req.on("error", () => finish(false));
  });
}

function isPortFree(host, port) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.once("error", () => resolve(false));
    srv.once("listening", () => {
      srv.close(() => resolve(true));
    });
    srv.listen(port, host);
  });
}

function findFreePort(host) {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.once("listening", () => {
      const addr = srv.address();
      const chosen = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => resolve(chosen));
    });
    srv.listen(0, host);
  });
}

const MAX_LINE_BUFFER_CHARS = 16 * 1024;
const MAX_LOG_LINE_CHARS = 1024;

function isProcRunning(proc) {
  return Boolean(proc && proc.exitCode === null && proc.signalCode === null);
}

function attachLineReader(stream, onLine) {
  if (!stream) return;
  let buffer = "";
  stream.setEncoding("utf8");
  stream.on("data", (chunk) => {
    buffer += chunk;
    const lines = buffer.split(/\r\n|\n|\r/);
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line) onLine(line);
    }
    if (buffer.length > MAX_LINE_BUFFER_CHARS) {
      onLine(buffer);
      buffer = "";
    }
  });
  stream.on("end", () => {
    if (buffer) onLine(buffer);
    buffer = "";
  });
}

async function probeBackendReady(host, port) {
  return probeHealth(`http://${host}:${port}/api/health`);
}

function waitForBackendReady(proc, host, port, recentLogs, startSeq = windowAllClosedSeq) {
  const healthUrl = `http://${host}:${port}/api/health`;
  return new Promise((resolve, reject) => {
    let settled = false;
    let pollTimer = null;
    const deadline = Date.now() + STARTUP_TIMEOUT_MS;

    const cleanup = () => {
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      proc.removeListener("error", onError);
      proc.removeListener("exit", onExit);
    };

    const succeed = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };

    const fail = (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };

    const onError = (err) => {
      fail(new Error(`Unable to start backend process (uv): ${err.message}`));
    };

    const onExit = (code, signal) => {
      if (isQuitting || windowAllClosedSeq !== startSeq) {
        fail(new Error("Startup cancelled."));
        return;
      }
      const tail = recentLogs.slice(-8).join("\n").trim();
      const why = signal ? `signal ${signal}` : `exit code ${code}`;
      fail(
        new Error(
          `BromideLab backend exited before becoming ready (${why}).${tail ? `\n\n${tail}` : ""}`
        )
      );
    };

    proc.on("error", onError);
    proc.on("exit", onExit);

    const poll = async () => {
      if (settled) return;
      if (isQuitting || windowAllClosedSeq !== startSeq) {
        fail(new Error("Startup cancelled."));
        return;
      }
      if (await probeBackendReady(host, port)) {
        if (!settled) {
          sendSplash("Darkroom workspace ready", 1.0);
          succeed();
        }
        return;
      }
      if (settled) return;
      if (isQuitting || windowAllClosedSeq !== startSeq) {
        fail(new Error("Startup cancelled."));
        return;
      }
      if (Date.now() >= deadline) {
        const tail = recentLogs.slice(-8).join("\n").trim();
        fail(
          new Error(
            `Timed out after ${STARTUP_TIMEOUT_MS / 1000}s waiting for BromideLab backend at ${healthUrl}.${
              tail ? `\n\n${tail}` : ""
            }`
          )
        );
        return;
      }
      pollTimer = setTimeout(poll, POLL_INTERVAL_MS);
    };

    poll();
  });
}

function detachCrashListener(proc) {
  if (proc && backendCrashListener) {
    proc.removeListener("exit", backendCrashListener);
    backendCrashListener = null;
  }
}

function attachPostStartupCrashListener(proc, recentLogs) {
  detachCrashListener(proc);
  backendCrashListener = (code, signal) => {
    backendCrashListener = null;
    if (pyProc === proc) pyProc = null;
    if (isQuitting) return;
    const tail = recentLogs.slice(-10).join("\n").trim();
    if (mainWin && !mainWin.isDestroyed()) {
      mainWin.webContents.send("bromide:backend-crashed", { code, signal, tail });
    }
  };
  proc.once("exit", backendCrashListener);
}

async function ensureBackendRunning({
  host,
  port,
  sourceDir,
  alreadyProbed = false,
  backendUp = false,
  startSeq = windowAllClosedSeq,
}) {
  const isUp = alreadyProbed ? Boolean(backendUp) : await probeBackendReady(host, port);
  if (isQuitting || windowAllClosedSeq !== startSeq) {
    return;
  }
  if (isUp) {
    ownsBackend = false;
    sendSplash("Attached to running BromideLab server…", 0.9);
    return;
  }

  ownsBackend = true;
  sendSplash("Starting BromideLab photochemical engine…", 0.12);

  const projectRoot = path.resolve(__dirname, "..");
  const env = { ...process.env };
  delete env.ELECTRON_RUN_AS_NODE;
  if (!env.PYTHONUNBUFFERED) {
    env.PYTHONUNBUFFERED = "1";
  }

  const uiArgs = ["ui", "--host", host, "--port", String(port), "--no-warm"];
  const envBackend = (process.env.BROMIDELAB_RENDER_BACKEND || "").trim().toLowerCase();
  if (process.argv.includes("--cpu") || envBackend === "cpu") {
    uiArgs.push("--cpu");
  } else if (process.argv.includes("--gpu") || envBackend === "wgpu") {
    uiArgs.push("--gpu");
  }
  if (sourceDir) {
    uiArgs.push("--source", sourceDir);
    sendSplash("Opening project (warming 1280 px cache in background)…", 0.52);
  } else {
    sendSplash("Preparing project launcher…", 0.52);
  }

  // Standalone zip mode: use bundled Python runtime when provided (no `uv` needed).
  const bundledPython = process.env.BROMIDELAB_PYTHON
    ? process.env.BROMIDELAB_PYTHON.trim()
    : "";
  const hasBundledPython = Boolean(bundledPython && fs.existsSync(bundledPython));
  const spawnCmd = hasBundledPython ? bundledPython : "uv";
  const spawnArgs = hasBundledPython
    ? ["-m", "bromidelab.cli", ...uiArgs]
    : ["run", "bromidelab", ...uiArgs];
  const spawnCwd = hasBundledPython && process.env.BROMIDELAB_CWD
    ? process.env.BROMIDELAB_CWD
    : projectRoot;

  const proc = spawn(
    spawnCmd,
    spawnArgs,
    {
      cwd: spawnCwd,
      env,
      detached: process.platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"],
    }
  );
  pyProc = proc;
  lastBackendPgid = process.platform !== "win32" && proc.pid ? proc.pid : null;
  proc.once("exit", () => {
    if (pyProc === proc) pyProc = null;
  });

  const recentLogs = [];
  const handleOutputLine = (line) => {
    recentLogs.push(line.slice(0, MAX_LOG_LINE_CHARS));
    if (recentLogs.length > 30) recentLogs.shift();

    if (line.includes("Warming preview cache")) {
      sendSplash("Decoding & warming RAW preview cache…", 0.42);
    } else if (line.includes("Cache ready")) {
      sendSplash("Photochemical engine & Metal OIDN ready", 0.85);
    }
  };

  attachLineReader(proc.stdout, handleOutputLine);
  attachLineReader(proc.stderr, handleOutputLine);

  try {
    await waitForBackendReady(proc, host, port, recentLogs, startSeq);
  } catch (err) {
    if (isQuitting || windowAllClosedSeq !== startSeq) {
      return;
    }
    throw err;
  }
  if (!isQuitting && windowAllClosedSeq === startSeq && ownsBackend && isProcRunning(proc)) {
    attachPostStartupCrashListener(proc, recentLogs);
  }
}

function fetchInitialSettings(uiOrigin) {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (settings) => {
      if (settled) return;
      settled = true;
      resolve(settings);
    };

    let req = null;
    try {
      const targetUrl = new URL("/api/settings", uiOrigin);
      req = http.get(targetUrl, (res) => {
        if (res.statusCode !== 200) {
          res.resume();
          finish({});
          return;
        }
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
          if (body.length > 65536) {
            req.destroy();
            finish({});
          }
        });
        res.on("end", () => {
          try {
            const parsed = JSON.parse(body);
            const settings =
              parsed && typeof parsed === "object" && parsed.settings && typeof parsed.settings === "object"
                ? parsed.settings
                : parsed;
            finish(settings && typeof settings === "object" ? settings : {});
          } catch {
            finish({});
          }
        });
        res.on("error", () => finish({}));
      });
    } catch {
      finish({});
      return;
    }

    req.setTimeout(INITIAL_SETTINGS_TIMEOUT_MS, () => {
      req.destroy();
      finish({});
    });
    req.on("error", () => finish({}));
  });
}

function normalizeAppearance(raw, fallback = currentAppearance) {
  const src = raw && typeof raw === "object" ? raw : {};
  const rawTransparent = src.transparentMode ?? src.transparent_mode;
  const rawBlurEnabled = src.blurEnabled ?? src.blur_enabled;
  const rawBlurRadius = src.blurRadius ?? src.blur_radius;
  const rawBlurType = src.blurType ?? src.blur_type;
  const fallbackRadius = Number.isFinite(Number(fallback.blurRadius)) ? Number(fallback.blurRadius) : 16;
  const parsedRadius = Number(rawBlurRadius);
  return {
    transparentMode:
      rawTransparent === undefined ? Boolean(fallback.transparentMode) : Boolean(rawTransparent),
    blurEnabled:
      rawBlurEnabled === undefined ? Boolean(fallback.blurEnabled) : Boolean(rawBlurEnabled),
    blurRadius: Number.isFinite(parsedRadius) ? Math.max(0, Math.min(40, Math.round(parsedRadius))) : fallbackRadius,
    blurType: typeof rawBlurType === "string" ? rawBlurType : fallback.blurType,
  };
}

function applyWindowAppearance(win, appearance) {
  currentAppearance = {
    ...normalizeAppearance(appearance, currentAppearance),
    transparentMode: false,
  };
  if (win && !win.isDestroyed()) {
    try {
      win.setBackgroundColor("#181715");
    } catch {
      // Ignore if platform rejects background update
    }
    if (process.platform === "darwin" && typeof win.setVibrancy === "function") {
      try {
        win.setVibrancy(null);
      } catch {
        // Ignore vibrancy errors on unsupported window/OS configurations
      }
    }
    if (process.platform === "win32" && typeof win.setBackgroundMaterial === "function") {
      try {
        win.setBackgroundMaterial("none");
      } catch {
        // Ignore if Windows rejects background material
      }
    }
  }
  return {
    ok: Boolean(win && !win.isDestroyed()),
    appliedVibrancy: null,
    appliedMaterial: null,
    supportsVibrancy: false,
    supportsBackgroundMaterial: false,
    transparentWindow: false,
  };
}

function makeEditUndoRedoItem(label, accelerator, action, ipcChannel) {
  return {
    label,
    accelerator,
    click: async () => {
      if (!mainWin || mainWin.isDestroyed()) return;
      const wc = mainWin.webContents;
      const isEditable = await wc
        .executeJavaScript(
          `(() => {
            const el = document.activeElement;
            if (!el) return false;
            if (el.isContentEditable) return true;
            const tag = el.tagName;
            if (el.readOnly || el.disabled) return false;
            if (tag === "TEXTAREA") return true;
            if (tag === "INPUT") {
              return !["range", "checkbox", "radio", "button"].includes((el.type || "").toLowerCase());
            }
            return false;
          })()`,
          true
        )
        .catch(() => false);
      if (!mainWin || mainWin.isDestroyed() || !wc || wc.isDestroyed()) return;
      if (isEditable) {
        if (action === "undo") wc.undo();
        else wc.redo();
      } else {
        wc.send(ipcChannel);
      }
    },
  };
}

function buildAppMenu() {
  const isMac = process.platform === "darwin";
  const openSettingsItem = {
    label: "Settings…",
    accelerator: "CommandOrControl+,",
    click: () => {
      if (mainWin && !mainWin.isDestroyed()) {
        mainWin.webContents.send("bromide:menu-open-settings");
      }
    },
  };
  const template = [
    ...(isMac
      ? [
          {
            label: "BromideLab",
            submenu: [
              { role: "about", label: "About BromideLab" },
              { type: "separator" },
              openSettingsItem,
              { type: "separator" },
              { role: "services" },
              { type: "separator" },
              { role: "hide", label: "Hide BromideLab" },
              { role: "hideOthers" },
              { role: "unhide" },
              { type: "separator" },
              { role: "quit", label: "Quit BromideLab" },
            ],
          },
        ]
      : []),
    {
      label: "File",
      submenu: [
        {
          label: "Open Project…",
          accelerator: "CommandOrControl+O",
          click: () => {
            if (mainWin && !mainWin.isDestroyed()) {
              mainWin.webContents.send("bromide:menu-open-project");
            }
          },
        },
        ...(!isMac ? [{ type: "separator" }, openSettingsItem] : []),
        { type: "separator" },
        isMac ? { role: "close" } : { role: "quit" },
      ],
    },
    {
      label: "Edit",
      submenu: [
        makeEditUndoRedoItem("Undo", "CommandOrControl+Z", "undo", "bromide:menu-undo"),
        makeEditUndoRedoItem(
          "Redo",
          isMac ? "Shift+CommandOrControl+Z" : "CmdOrCtrl+Shift+Z",
          "redo",
          "bromide:menu-redo"
        ),
        { type: "separator" },
        { role: "cut" },
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "forceReload" },
        {
          label: "Toggle Developer Tools",
          accelerator: "Alt+CommandOrControl+I",
          click: () => {
            if (mainWin && !mainWin.isDestroyed()) {
              mainWin.webContents.toggleDevTools();
            }
          },
        },
        { type: "separator" },
        { role: "resetZoom" },
        { role: "zoomIn" },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
    {
      label: "Window",
      submenu: [
        { role: "minimize" },
        ...(isMac
          ? [{ role: "zoom" }, { type: "separator" }, { role: "front" }]
          : [{ role: "close" }]),
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

async function createMainWindow({ uiUrl, uiOrigin, uiPathname, devMode }, initialSettings = {}) {
  const isMac = process.platform === "darwin";
  const isWin = process.platform === "win32";
  const win = new BrowserWindow({
    width: 1480,
    height: 940,
    minWidth: 1120,
    minHeight: 720,
    show: false,
    transparent: false,
    backgroundColor: "#181715",
    ...(HAS_ICON_PNG ? { icon: ICON_PNG } : {}),
    hasShadow: true,
    ...(isMac
      ? {
          titleBarStyle: "hiddenInset",
          trafficLightPosition: { x: 14, y: 14 },
        }
      : {}),
    ...(isWin
      ? {
          titleBarStyle: "hidden",
          titleBarOverlay: {
            color: "#161615",
            symbolColor: "#d6d3cd",
            height: 44,
          },
          autoHideMenuBar: true,
        }
      : {}),
    title: "BromideLab · Film Simulation Darkroom",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  if (isWin && typeof win.setMenuBarVisibility === "function") {
    win.setMenuBarVisibility(false);
  }

  mainWin = win;
  applyWindowAppearance(win, initialSettings);

  win.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {});
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  const isAllowedMainNav = (targetUrl) => {
    try {
      const parsed = new URL(targetUrl);
      if (parsed.origin !== uiOrigin) return false;
      const allowedPath = uiPathname || "/";
      return parsed.pathname === allowedPath || parsed.pathname === "/";
    } catch {
      return false;
    }
  };
  win.webContents.on("will-navigate", (event, targetUrl) => {
    if (!isAllowedMainNav(targetUrl)) {
      event.preventDefault();
    }
  });
  win.webContents.on("will-redirect", (event, targetUrl) => {
    if (!isAllowedMainNav(targetUrl)) {
      event.preventDefault();
    }
  });

  win.on("closed", () => {
    if (mainWin === win) mainWin = null;
  });

  const wc = win.webContents;
  wc.on("did-finish-load", () => {
    if (pendingForwardedSource && !win.isDestroyed() && !wc.isDestroyed()) {
      const sourceDir = pendingForwardedSource;
      pendingForwardedSource = null;
      wc.send("bromide:menu-open-project", { sourceDir });
    }
  });

  await new Promise((resolve, reject) => {
    let settled = false;
    let fallbackTimer = null;

    const cleanup = () => {
      if (fallbackTimer) {
        clearTimeout(fallbackTimer);
        fallbackTimer = null;
      }
      if (!win.isDestroyed()) {
        win.removeListener("ready-to-show", onReady);
        win.removeListener("closed", onClosed);
      }
      if (wc && !wc.isDestroyed()) {
        wc.removeListener("did-finish-load", onDidFinishLoad);
        wc.removeListener("did-fail-load", onFail);
      }
    };

    const onReady = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };

    const onDidFinishLoad = () => {
      if (settled || fallbackTimer) return;
      fallbackTimer = setTimeout(onReady, 400);
    };

    const onClosed = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("Main window closed before loading."));
    };

    const onFail = (_ev, errorCode, errorDescription, validatedURL, isMainFrame) => {
      if (!isMainFrame || errorCode === -3 || settled) return;
      settled = true;
      cleanup();
      reject(new Error(`Failed to load ${validatedURL || uiUrl}: ${errorDescription} (${errorCode})`));
    };

    win.once("ready-to-show", onReady);
    win.once("closed", onClosed);
    wc.once("did-finish-load", onDidFinishLoad);
    wc.on("did-fail-load", onFail);

    win.loadURL(uiUrl).catch((err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });
  });

  if (splashWin && !splashWin.isDestroyed()) {
    const wait = Math.max(0, MIN_SPLASH_MS - (Date.now() - splashShownAt));
    if (wait > 0) {
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
  }

  if (isQuitting || win.isDestroyed()) return;

  win.show();
  if (devMode) {
    win.webContents.openDevTools({ mode: "bottom" });
  }
  if (splashWin && !splashWin.isDestroyed()) {
    splashWin.close();
  }
}

function assertMainSender(ev, opts = options) {
  if (!mainWin || mainWin.isDestroyed() || ev?.sender !== mainWin.webContents) {
    throw new Error("Unauthorized IPC sender");
  }
  const frame = ev?.senderFrame;
  if (!frame || frame !== mainWin.webContents.mainFrame) {
    throw new Error("Unauthorized IPC frame");
  }
  if (opts?.uiOrigin) {
    let frameOrigin = "";
    try {
      frameOrigin = new URL(frame.url || "").origin;
    } catch {
      frameOrigin = "";
    }
    if (frameOrigin !== opts.uiOrigin) {
      throw new Error("Unauthorized IPC origin");
    }
  }
}

function registerIpcHandlers(opts) {
  ipcMain.handle("bromide:pick-folder", async (ev) => {
    assertMainSender(ev, opts);
    const dialogOpts = {
      title: "Select Project Folder (Folder of Images)",
      properties: ["openDirectory"],
    };
    const res =
      mainWin && !mainWin.isDestroyed()
        ? await dialog.showOpenDialog(mainWin, dialogOpts)
        : await dialog.showOpenDialog(dialogOpts);
    return {
      cancelled: res.canceled,
      folderPath: res.filePaths?.[0] || null,
    };
  });

  ipcMain.handle("bromide:toggle-devtools", (ev) => {
    assertMainSender(ev, opts);
    if (mainWin && !mainWin.isDestroyed()) {
      mainWin.webContents.toggleDevTools();
    }
  });

  ipcMain.handle("bromide:app-info", (ev) => {
    assertMainSender(ev, opts);
    return {
      isElectron: true,
      versions: process.versions,
      cdpPort: opts.cdpPort,
      port: opts.port,
      uiUrl: opts.uiUrl,
      devMode: opts.devMode,
    };
  });

  ipcMain.handle("bromide:set-window-appearance", (ev, payload) => {
    assertMainSender(ev, opts);
    return applyWindowAppearance(mainWin, payload);
  });

  ipcMain.handle("bromide:appearance-capabilities", (ev) => {
    assertMainSender(ev, opts);
    return {
      isElectron: true,
      isMac: process.platform === "darwin",
      isWin: process.platform === "win32",
      supportsVibrancy: false,
      supportsBackgroundMaterial: false,
      transparentWindow: false,
      blurTypes: [],
    };
  });

  ipcMain.handle("bromide:restart-backend", async (ev, rawDir) => {
    assertMainSender(ev, opts);
    if (pendingRestartPromise) {
      return pendingRestartPromise;
    }
    pendingRestartPromise = (async () => {
      try {
        await stopBackendTracked();
        if (isQuitting) {
          return { ok: false, error: "Application is quitting." };
        }
        const sourceDir =
          typeof rawDir === "string" && rawDir.trim() ? rawDir.trim() : opts.sourceDir;
        await ensureBackendRunning({ ...opts, sourceDir });
        return { ok: true };
      } catch (err) {
        await stopBackendTracked();
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      } finally {
        pendingRestartPromise = null;
      }
    })();
    return pendingRestartPromise;
  });
}

function isPgidAlive(pgid) {
  if (!pgid || process.platform === "win32") return false;
  try {
    process.kill(-pgid, 0);
    return true;
  } catch (err) {
    return Boolean(err && err.code !== "ESRCH");
  }
}

function killProcessGroup(pgid, proc, signal, onDone) {
  if (process.platform === "win32") {
    if (proc && proc.pid) {
      try {
        execFile(
          "taskkill",
          ["/PID", String(proc.pid), "/T", "/F"],
          { windowsHide: true },
          (err) => {
            if (err && isProcRunning(proc)) {
              try {
                proc.kill(signal);
              } catch {
                // Ignore if already exited
              }
            }
            onDone?.();
          }
        );
        return;
      } catch {
        // Fall through to direct proc.kill if taskkill cannot be launched
      }
    }
    if (proc) {
      try {
        proc.kill(signal);
      } catch {
        // Ignore if already exited
      }
    }
    onDone?.();
    return;
  }
  if (pgid) {
    try {
      process.kill(-pgid, signal);
      return;
    } catch {
      // Fall through to direct proc.kill if process group is already gone
    }
  }
  if (!proc) return;
  try {
    proc.kill(signal);
  } catch {
    // Ignore if already exited
  }
}

function stopBackend() {
  const proc = pyProc;
  const pgid = lastBackendPgid || (process.platform !== "win32" && proc?.pid ? proc.pid : null);
  const procAlive = isProcRunning(proc);
  const pgidAlive = isPgidAlive(pgid);

  if (!ownsBackend || (!procAlive && !pgidAlive)) {
    if (proc) detachCrashListener(proc);
    if (!pgidAlive) lastBackendPgid = null;
    return Promise.resolve();
  }
  detachCrashListener(proc);

  return new Promise((resolve) => {
    let settled = false;
    let killTimer = null;
    let postKillTimer = null;
    let pollTimer = null;
    let escalated = false;
    let winTaskkillPending = process.platform === "win32" && Boolean(proc && proc.pid);

    const cleanup = () => {
      if (killTimer) {
        clearTimeout(killTimer);
        killTimer = null;
      }
      if (postKillTimer) {
        clearTimeout(postKillTimer);
        postKillTimer = null;
      }
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      if (proc) proc.removeListener("exit", checkGone);
    };

    const finish = (clearPgid) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (pyProc === proc) pyProc = null;
      if (clearPgid && lastBackendPgid === pgid) lastBackendPgid = null;
      resolve();
    };

    const checkGone = () => {
      const stillProc = isProcRunning(proc);
      const stillGroup = isPgidAlive(pgid);
      if (!stillProc && !stillGroup && !winTaskkillPending) {
        finish(true);
      }
    };

    if (proc) proc.once("exit", checkGone);
    killProcessGroup(pgid, proc, "SIGTERM", () => {
      winTaskkillPending = false;
      checkGone();
    });

    pollTimer = setInterval(checkGone, PGID_POLL_MS);
    pollTimer.unref?.();

    killTimer = setTimeout(() => {
      if (settled) return;
      escalated = true;
      if (isProcRunning(proc) || isPgidAlive(pgid)) {
        killProcessGroup(pgid, proc, "SIGKILL", () => {
          winTaskkillPending = false;
          checkGone();
        });
      }
      // Give kernel a brief moment to reap, then release caller regardless.
      postKillTimer = setTimeout(() => {
        if (!settled && escalated) finish(!isPgidAlive(pgid));
      }, 250);
      postKillTimer.unref?.();
    }, SIGKILL_GRACE_MS);
    killTimer.unref?.();
  });
}

function beginGracefulQuit() {
  if (shutdownDone || shutdownInProgress) return;
  shutdownInProgress = true;
  isQuitting = true;
  void stopBackendTracked().finally(() => {
    shutdownDone = true;
    app.quit();
  });
}

app.on("second-instance", (_ev, argv) => {
  const forwardedSource = getCliArg("source", argv)?.trim() || "";
  if (mainWin && !mainWin.isDestroyed()) {
    const wc = mainWin.webContents;
    if (forwardedSource) {
      if (wc && !wc.isDestroyed() && !wc.isLoadingMainFrame()) {
        wc.send("bromide:menu-open-project", { sourceDir: forwardedSource });
      } else {
        pendingForwardedSource = forwardedSource;
      }
    }
    if (mainWin.isMinimized()) mainWin.restore();
    mainWin.show();
    mainWin.focus();
    return;
  }
  if (forwardedSource) {
    pendingForwardedSource = forwardedSource;
  }
  if (splashWin && !splashWin.isDestroyed()) {
    if (splashWin.isMinimized()) splashWin.restore();
    splashWin.show();
    splashWin.focus();
    return;
  }
  if (process.platform === "darwin" && !isQuitting) {
    void launchFreshLauncherWindow();
  }
});

function stopBackendTracked() {
  if (!pendingStopPromise) {
    pendingStopPromise = stopBackend().finally(() => {
      pendingStopPromise = null;
    });
  }
  return pendingStopPromise;
}

async function launchFreshLauncherWindow() {
  if (isReopening || isQuitting) return;
  isReopening = true;
  try {
    if (pendingStopPromise) {
      await pendingStopPromise;
    }
    if (isQuitting) return;
    // Open fresh Select Project launcher (do not reopen the previously closed CLI --source project).
    options.sourceDir = null;
    let alreadyProbed = false;
    let backendUp = false;
    const hasExplicitUiUrl = Boolean(getCliArg("ui-url") || process.env.BROMIDELAB_UI_URL);
    if (!hasExplicitUiUrl) {
      alreadyProbed = true;
      backendUp = await probeBackendReady(options.host, options.port);
      if (!backendUp) {
        const free = await isPortFree(options.host, options.port);
        if (!free) {
          const altPort = await findFreePort(options.host);
          if (altPort > 0) {
            options.port = altPort;
            options.uiUrl = `http://${options.host}:${altPort}/`;
            options.uiOrigin = `http://${options.host}:${altPort}`;
          }
        }
      }
    }
    if (isQuitting) return;
    const startSeq = windowAllClosedSeq;
    createSplashWindow();
    await ensureBackendRunning({ ...options, alreadyProbed, backendUp, startSeq });
    if (isQuitting || windowAllClosedSeq !== startSeq) return;
    await createMainWindow(options);
  } catch (err) {
    if (!isQuitting) {
      const message = err instanceof Error ? err.message : String(err);
      dialog.showErrorBox("BromideLab Failed to Restart", message);
    }
    if (splashWin && !splashWin.isDestroyed()) splashWin.destroy();
    splashWin = null;
  } finally {
    isReopening = false;
  }
}

app.on("window-all-closed", () => {
  windowAllClosedSeq += 1;
  if (process.platform === "darwin" && !isQuitting) {
    mainWin = null;
    splashWin = null;
    void stopBackendTracked();
    return;
  }
  beginGracefulQuit();
});

app.on("activate", () => {
  if (process.platform !== "darwin" || isQuitting) return;
  const openWindows = BrowserWindow.getAllWindows().filter((w) => !w.isDestroyed());
  if (openWindows.length === 0) {
    void launchFreshLauncherWindow();
    return;
  }
  const target = mainWin && !mainWin.isDestroyed() ? mainWin : openWindows[0];
  if (target && !target.isDestroyed()) {
    if (target.isMinimized()) target.restore();
    target.show();
    target.focus();
  }
});

app.on("before-quit", (ev) => {
  if (!shutdownDone && ownsBackend && (isProcRunning(pyProc) || isPgidAlive(lastBackendPgid))) {
    ev.preventDefault();
    beginGracefulQuit();
    return;
  }
  isQuitting = true;
});

app.on("will-quit", () => {
  isQuitting = true;
  if (!shutdownDone) void stopBackendTracked();
});

process.on("SIGINT", () => {
  beginGracefulQuit();
});

process.on("SIGTERM", () => {
  beginGracefulQuit();
});

app
  .whenReady()
  .then(async () => {
    if (optionError) {
      throw optionError;
    }

    if (session?.defaultSession) {
      session.defaultSession.setPermissionRequestHandler((_wc, _permission, callback) => {
        callback(false);
      });
      if (typeof session.defaultSession.setPermissionCheckHandler === "function") {
        session.defaultSession.setPermissionCheckHandler(() => false);
      }
    }

    buildAppMenu();
    if (process.platform === "darwin" && HAS_ICON_PNG && app.dock && typeof app.dock.setIcon === "function") {
      try {
        app.dock.setIcon(ICON_PNG);
      } catch {
        // Non-fatal if dock icon cannot be set
      }
    }
    let alreadyProbed = false;
    let backendUp = false;
    const hasExplicitUiUrl = Boolean(getCliArg("ui-url") || process.env.BROMIDELAB_UI_URL);
    if (!hasExplicitUiUrl) {
      alreadyProbed = true;
      backendUp = await probeBackendReady(options.host, options.port);
      if (!backendUp) {
        const free = await isPortFree(options.host, options.port);
        if (!free) {
          const altPort = await findFreePort(options.host);
          if (altPort > 0) {
            options.port = altPort;
            options.uiUrl = `http://${options.host}:${altPort}/`;
            options.uiOrigin = `http://${options.host}:${altPort}`;
          }
        }
      }
    }
    registerIpcHandlers(options);
    if (isQuitting) return;
    const startSeq = windowAllClosedSeq;
    createSplashWindow();
    await ensureBackendRunning({ ...options, alreadyProbed, backendUp, startSeq });
    if (isQuitting || windowAllClosedSeq !== startSeq) return;
    await createMainWindow(options);
  })
  .catch((err) => {
    if (!isQuitting) {
      const message = err instanceof Error ? err.message : String(err);
      dialog.showErrorBox("BromideLab Failed to Start", message);
    }
    isQuitting = true;
    void stopBackendTracked().finally(() => {
      if (splashWin && !splashWin.isDestroyed()) splashWin.destroy();
      if (mainWin && !mainWin.isDestroyed()) mainWin.destroy();
      shutdownDone = true;
      app.quit();
    });
  });
