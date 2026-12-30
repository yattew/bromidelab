"use strict";

const { app, BrowserWindow, Menu, dialog, ipcMain, session, shell } = require("electron");
const { readAppVersion, getCliArg, parseOptions } = require("./lib/options");
const { createBackendController } = require("./lib/backend");
const { createWindowManager } = require("./lib/windows");
const { registerIpcHandlers } = require("./lib/ipc");

const APP_VERSION = readAppVersion(__dirname);

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.exit(0);
  return;
}

let isQuitting = false;
let shutdownInProgress = false;
let shutdownDone = false;
let isReopening = false;
let windowAllClosedSeq = 0;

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

const windows = createWindowManager({
  electronDir: __dirname,
  BrowserWindow,
  Menu,
  dialog,
  shell,
  isQuitting: () => isQuitting,
});

const backend = createBackendController({
  electronDir: __dirname,
  sendSplash: windows.sendSplash,
  onCrash: (payload) => windows.sendToMain("bromide:backend-crashed", payload),
  isQuitting: () => isQuitting,
  getWindowSeq: () => windowAllClosedSeq,
});

function beginGracefulQuit() {
  if (shutdownDone || shutdownInProgress) return;
  shutdownInProgress = true;
  isQuitting = true;
  void backend.stopBackendTracked().finally(() => {
    shutdownDone = true;
    app.quit();
  });
}

app.on("second-instance", (_ev, argv) => {
  const forwardedSource = getCliArg("source", argv)?.trim() || "";
  const mainWin = windows.getMainWin();
  if (mainWin && !mainWin.isDestroyed()) {
    const wc = mainWin.webContents;
    if (forwardedSource) {
      if (wc && !wc.isDestroyed() && !wc.isLoadingMainFrame()) {
        wc.send("bromide:menu-open-project", { sourceDir: forwardedSource });
      } else {
        windows.setPendingForwardedSource(forwardedSource);
      }
    }
    if (mainWin.isMinimized()) mainWin.restore();
    mainWin.show();
    mainWin.focus();
    return;
  }
  if (forwardedSource) {
    windows.setPendingForwardedSource(forwardedSource);
  }
  const splashWin = windows.getSplashWin();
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

async function launchFreshLauncherWindow() {
  if (isReopening || isQuitting) return;
  isReopening = true;
  try {
    const pendingStop = backend.waitForPendingStop();
    if (pendingStop) {
      await pendingStop;
    }
    if (isQuitting) return;
    // Open fresh Select Project launcher (do not reopen the previously closed CLI --source project).
    options.sourceDir = null;
    const { alreadyProbed, backendUp } = await backend.resolveStartupPort(options);
    if (isQuitting) return;
    const startSeq = windowAllClosedSeq;
    windows.createSplashWindow();
    await backend.ensureBackendRunning({ ...options, alreadyProbed, backendUp, startSeq });
    if (isQuitting || windowAllClosedSeq !== startSeq) return;
    await windows.createMainWindow(options);
  } catch (err) {
    if (!isQuitting) {
      const message = err instanceof Error ? err.message : String(err);
      dialog.showErrorBox("BromideLab Failed to Restart", message);
    }
    windows.destroySplash();
  } finally {
    isReopening = false;
  }
}

app.on("window-all-closed", () => {
  windowAllClosedSeq += 1;
  if (process.platform === "darwin" && !isQuitting) {
    windows.clearWindows();
    void backend.stopBackendTracked();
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
  const mainWin = windows.getMainWin();
  const target = mainWin && !mainWin.isDestroyed() ? mainWin : openWindows[0];
  if (target && !target.isDestroyed()) {
    if (target.isMinimized()) target.restore();
    target.show();
    target.focus();
  }
});

app.on("before-quit", (ev) => {
  if (!shutdownDone && backend.hasLiveOwnedBackend()) {
    ev.preventDefault();
    beginGracefulQuit();
    return;
  }
  isQuitting = true;
});

app.on("will-quit", () => {
  isQuitting = true;
  if (!shutdownDone) void backend.stopBackendTracked();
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

    windows.buildAppMenu();
    if (
      process.platform === "darwin" &&
      windows.hasIconPng &&
      app.dock &&
      typeof app.dock.setIcon === "function"
    ) {
      try {
        app.dock.setIcon(windows.iconPng);
      } catch {
        // Non-fatal if dock icon cannot be set
      }
    }
    const { alreadyProbed, backendUp } = await backend.resolveStartupPort(options);
    registerIpcHandlers({
      ipcMain,
      dialog,
      shell,
      opts: options,
      getMainWin: windows.getMainWin,
      backend,
      isQuitting: () => isQuitting,
    });
    if (isQuitting) return;
    const startSeq = windowAllClosedSeq;
    windows.createSplashWindow();
    await backend.ensureBackendRunning({ ...options, alreadyProbed, backendUp, startSeq });
    if (isQuitting || windowAllClosedSeq !== startSeq) return;
    await windows.createMainWindow(options);
  })
  .catch((err) => {
    if (!isQuitting) {
      const message = err instanceof Error ? err.message : String(err);
      dialog.showErrorBox("BromideLab Failed to Start", message);
    }
    isQuitting = true;
    void backend.stopBackendTracked().finally(() => {
      windows.destroyAll();
      shutdownDone = true;
      app.quit();
    });
  });
