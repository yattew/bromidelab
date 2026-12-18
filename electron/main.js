"use strict";

const { app, BrowserWindow, Menu, dialog, ipcMain } = require("electron");
const { spawn } = require("child_process");
const http = require("http");
const path = require("path");

const HEALTH_TIMEOUT_MS = 800;
const STARTUP_TIMEOUT_MS = 90_000;
const POLL_INTERVAL_MS = 250;
const MIN_SPLASH_MS = 1000;

let splashWin = null;
let mainWin = null;
let pyProc = null;
let ownsBackend = false;
let splashShownAt = 0;
let splashReady = false;
let latestSplashStatus = null;
let isQuitting = false;

function getCliArg(name) {
  const prefix = `--${name}=`;
  for (let i = 1; i < process.argv.length; i += 1) {
    const arg = process.argv[i];
    if (arg.startsWith(prefix)) return arg.slice(prefix.length);
    if (arg === `--${name}` && i + 1 < process.argv.length && !process.argv[i + 1].startsWith("--")) {
      return process.argv[i + 1];
    }
  }
  return undefined;
}

function parseOptions() {
  const host = "127.0.0.1";
  const rawPort = getCliArg("port") || process.env.BROMIDELAB_PORT || "8765";
  const port = Number.parseInt(rawPort, 10);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid port value: ${rawPort}`);
  }

  const uiUrl = getCliArg("ui-url") || process.env.BROMIDELAB_UI_URL || `http://${host}:${port}/`;
  const parsedUrl = new URL(uiUrl);
  if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
    throw new Error(`Unsupported UI URL protocol: ${parsedUrl.protocol}`);
  }

  const rawSource = getCliArg("source") || process.env.BROMIDELAB_SOURCE || "";
  const sourceDir = rawSource.trim() || null;
  const devMode = process.argv.includes("--dev") || process.env.BROMIDELAB_DEV === "1";
  const rawCdp = getCliArg("cdp-port") || process.env.BROMIDELAB_CDP_PORT || "9222";
  const cdpPort = String(rawCdp).trim() || "9222";

  return { host, port, uiUrl, uiOrigin: parsedUrl.origin, sourceDir, devMode, cdpPort };
}

let options = null;
let optionError = null;
try {
  options = parseOptions();
} catch (err) {
  optionError = err;
}

const cdpPortForSwitch =
  options?.cdpPort ??
  (String(getCliArg("cdp-port") || process.env.BROMIDELAB_CDP_PORT || "9222").trim() || "9222");

const hasCdpSwitch =
  app.commandLine.hasSwitch("remote-debugging-port") ||
  process.argv.some((a) => a === "--remote-debugging-port" || a.startsWith("--remote-debugging-port="));

if (!hasCdpSwitch && cdpPortForSwitch !== "0") {
  app.commandLine.appendSwitch("remote-debugging-port", String(cdpPortForSwitch));
  app.commandLine.appendSwitch("remote-debugging-address", "127.0.0.1");
}

app.setName("BromideLab");
if (typeof app.setAboutPanelOptions === "function") {
  app.setAboutPanelOptions({
    applicationName: "BromideLab",
    applicationVersion: "2.0.0",
    copyright: "Photochemical RAW & Film Simulation Darkroom",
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
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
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
      const ok = res.statusCode === 200;
      res.resume();
      finish(ok);
    });

    req.setTimeout(HEALTH_TIMEOUT_MS, () => {
      req.destroy();
      finish(false);
    });
    req.on("error", () => finish(false));
  });
}

function attachLineReader(stream, onLine) {
  if (!stream) return;
  let buffer = "";
  stream.setEncoding("utf8");
  stream.on("data", (chunk) => {
    buffer += chunk;
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line) onLine(line);
    }
  });
  stream.on("end", () => {
    if (buffer) onLine(buffer);
    buffer = "";
  });
}

function waitForBackendReady(proc, healthUrl, recentLogs) {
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
      if (isQuitting) {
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
      if (settled || isQuitting) return;
      if (await probeHealth(healthUrl)) {
        if (!settled) {
          sendSplash("Darkroom workspace ready", 1.0);
          succeed();
        }
        return;
      }
      if (settled || isQuitting) return;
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

async function ensureBackendRunning({ host, port, sourceDir }) {
  const healthUrl = `http://${host}:${port}/api/config`;

  if (await probeHealth(healthUrl)) {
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

  const uiArgs = ["run", "bromidelab", "ui", "--host", host, "--port", String(port)];
  if (sourceDir) {
    uiArgs.push("--source", sourceDir);
  } else {
    uiArgs.push("--no-warm");
    sendSplash("Preparing project launcher…", 0.52);
  }

  const proc = spawn(
    "uv",
    uiArgs,
    {
      cwd: projectRoot,
      env,
      detached: process.platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"],
    }
  );
  pyProc = proc;
  proc.once("exit", () => {
    if (pyProc === proc) pyProc = null;
  });

  const recentLogs = [];
  const handleOutputLine = (line) => {
    recentLogs.push(line);
    if (recentLogs.length > 30) recentLogs.shift();

    if (line.includes("Warming preview cache")) {
      sendSplash("Decoding & warming RAW preview cache…", 0.42);
    } else if (line.includes("Cache ready")) {
      sendSplash("Photochemical engine & Metal OIDN ready", 0.85);
    }
  };

  attachLineReader(proc.stdout, handleOutputLine);
  attachLineReader(proc.stderr, handleOutputLine);

  await waitForBackendReady(proc, healthUrl, recentLogs);
}

function buildAppMenu() {
  const isMac = process.platform === "darwin";
  const template = [
    ...(isMac
      ? [
          {
            label: "BromideLab",
            submenu: [
              { role: "about", label: "About BromideLab" },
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
        { type: "separator" },
        isMac ? { role: "close" } : { role: "quit" },
      ],
    },
    {
      label: "Edit",
      submenu: [
        { role: "undo" },
        { role: "redo" },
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

async function createMainWindow({ uiUrl, uiOrigin, devMode }) {
  buildAppMenu();

  const win = new BrowserWindow({
    width: 1480,
    height: 940,
    minWidth: 1120,
    minHeight: 720,
    show: false,
    backgroundColor: "#111110",
    title: "BromideLab · Film Simulation Darkroom",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWin = win;

  win.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {});
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (event, targetUrl) => {
    try {
      if (new URL(targetUrl).origin !== uiOrigin) {
        event.preventDefault();
      }
    } catch {
      event.preventDefault();
    }
  });

  win.on("closed", () => {
    if (mainWin === win) mainWin = null;
  });

  await new Promise((resolve, reject) => {
    let settled = false;

    const cleanup = () => {
      win.removeListener("ready-to-show", onReady);
      win.removeListener("closed", onClosed);
      win.webContents.removeListener("did-fail-load", onFail);
    };

    const onReady = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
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
    win.webContents.on("did-fail-load", onFail);

    win.loadURL(uiUrl).catch((err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });
  });

  const wait = Math.max(0, MIN_SPLASH_MS - (Date.now() - splashShownAt));
  if (wait > 0) {
    await new Promise((resolve) => setTimeout(resolve, wait));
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

function registerIpcHandlers(opts) {
  ipcMain.handle("bromide:pick-folder", async () => {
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

  ipcMain.handle("bromide:toggle-devtools", () => {
    if (mainWin && !mainWin.isDestroyed()) {
      mainWin.webContents.toggleDevTools();
    }
  });

  ipcMain.handle("bromide:app-info", () => ({
    isElectron: true,
    versions: process.versions,
    cdpPort: opts.cdpPort,
    port: opts.port,
    uiUrl: opts.uiUrl,
    devMode: opts.devMode,
  }));
}

function stopBackend() {
  if (!ownsBackend || !pyProc || pyProc.killed) return;
  try {
    if (process.platform !== "win32" && pyProc.pid) {
      process.kill(-pyProc.pid, "SIGTERM");
    } else {
      pyProc.kill("SIGTERM");
    }
  } catch {
    try {
      pyProc.kill("SIGTERM");
    } catch {
      // Ignore if already exited
    }
  }
}

app.on("window-all-closed", () => {
  isQuitting = true;
  stopBackend();
  app.quit();
});

app.on("will-quit", () => {
  isQuitting = true;
  stopBackend();
});

process.on("SIGINT", () => {
  isQuitting = true;
  stopBackend();
  app.quit();
});

process.on("SIGTERM", () => {
  isQuitting = true;
  stopBackend();
  app.quit();
});

app
  .whenReady()
  .then(async () => {
    if (optionError) {
      throw optionError;
    }

    registerIpcHandlers(options);
    createSplashWindow();
    await ensureBackendRunning(options);
    if (isQuitting) return;
    await createMainWindow(options);
  })
  .catch((err) => {
    if (!isQuitting) {
      const message = err instanceof Error ? err.message : String(err);
      dialog.showErrorBox("BromideLab Failed to Start", message);
    }
    isQuitting = true;
    stopBackend();
    if (splashWin && !splashWin.isDestroyed()) splashWin.destroy();
    if (mainWin && !mainWin.isDestroyed()) mainWin.destroy();
    app.quit();
  });
