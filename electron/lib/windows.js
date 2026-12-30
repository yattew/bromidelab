"use strict";

const fs = require("fs");
const path = require("path");
const { MIN_SPLASH_MS } = require("./options");

function applyOpaqueAppearance(win) {
  if (!win || win.isDestroyed()) return;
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

function createWindowManager({ electronDir, BrowserWindow, Menu, dialog, shell, isQuitting }) {
  const iconPng = path.join(electronDir, "assets", "icon.png");
  const hasIconPng = fs.existsSync(iconPng);

  let splashWin = null;
  let mainWin = null;
  let splashShownAt = 0;
  let splashReady = false;
  let latestSplashStatus = null;
  let pendingForwardedSource = null;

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
      ...(hasIconPng ? { icon: iconPng } : {}),
      show: false,
      webPreferences: {
        preload: path.join(electronDir, "splash-preload.js"),
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
      },
    });

    win.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {});
    win.webContents.setWindowOpenHandler(({ url }) => {
      if (url === "https://github.com/yattew/bromidelab" || url === "https://github.com/yattew/bromidelab/") {
        void shell?.openExternal?.(url);
      }
      return { action: "deny" };
    });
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

    win.loadFile(path.join(electronDir, "splash.html")).catch(() => {
      // Ignore load failure if window is closing
    });

    splashWin = win;
    return win;
  }

  function makeEditMenuItem(label, accelerator, action, ipcChannel, { checkSelection = false } = {}) {
    const selectionLine = checkSelection
      ? "return Boolean(window.getSelection?.()?.toString());"
      : "return false;";
    return {
      label,
      accelerator,
      click: async () => {
        if (!mainWin || mainWin.isDestroyed()) return;
        const wc = mainWin.webContents;
        const useNative = await wc
          .executeJavaScript(
            `(() => {
              const el = document.activeElement;
              if (el) {
                if (el.isContentEditable) return true;
                const tag = el.tagName;
                if (!el.readOnly && !el.disabled) {
                  if (tag === "TEXTAREA") return true;
                  if (tag === "INPUT" && !["range", "checkbox", "radio", "button"].includes((el.type || "").toLowerCase())) return true;
                }
              }
              ${selectionLine}
            })()`,
            true
          )
          .catch(() => false);
        if (!mainWin || mainWin.isDestroyed() || !wc || wc.isDestroyed()) return;
        if (useNative) {
          wc[action]();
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
          makeEditMenuItem("Undo", "CommandOrControl+Z", "undo", "bromide:menu-undo"),
          makeEditMenuItem(
            "Redo",
            isMac ? "Shift+CommandOrControl+Z" : "CmdOrCtrl+Shift+Z",
            "redo",
            "bromide:menu-redo"
          ),
          { type: "separator" },
          { role: "cut" },
          makeEditMenuItem("Copy", "CommandOrControl+C", "copy", "bromide:menu-copy", {
            checkSelection: true,
          }),
          makeEditMenuItem("Paste", "CommandOrControl+V", "paste", "bromide:menu-paste", {
            checkSelection: true,
          }),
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

  async function createMainWindow({ uiUrl, uiOrigin, uiPathname, devMode }) {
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
      ...(hasIconPng ? { icon: iconPng } : {}),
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
        preload: path.join(electronDir, "preload.js"),
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
      },
    });

    if (isWin && typeof win.setMenuBarVisibility === "function") {
      win.setMenuBarVisibility(false);
    }

    mainWin = win;
    applyOpaqueAppearance(win);

    win.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {});
    win.webContents.setWindowOpenHandler(({ url }) => {
      if (url === "https://github.com/yattew/bromidelab" || url === "https://github.com/yattew/bromidelab/") {
        void shell?.openExternal?.(url);
      }
      return { action: "deny" };
    });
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

    let forceCloseApproved = false;
    win.on("close", (ev) => {
      if (isQuitting() || forceCloseApproved || win.isDestroyed()) return;
      ev.preventDefault();
      void (async () => {
        try {
          const res = await win.webContents.executeJavaScript(
            `(async () => {
              if (typeof window.__bromideBeforeClose === "function") {
                return await window.__bromideBeforeClose();
              }
              return { exporting: false };
            })()`,
            true
          );
          if (res && res.exporting) {
            const choice = await dialog.showMessageBox(win, {
              type: "warning",
              buttons: ["Keep Exporting", "Stop Export & Quit"],
              defaultId: 0,
              cancelId: 0,
              title: "Export In Progress",
              message: "An export batch is still running.",
              detail: "Closing now will stop the export and leave unfinished photos unexported.",
            });
            if (choice.response !== 1) return;
            await win.webContents.executeJavaScript(
              `(async () => { if (typeof window.__bromideCancelActiveExport === "function") await window.__bromideCancelActiveExport(); })()`,
              true
            ).catch(() => {});
          }
        } catch {
          // Ignore renderer errors during teardown
        }
        forceCloseApproved = true;
        if (!win.isDestroyed()) win.close();
      })();
    });

    if (splashWin && !splashWin.isDestroyed()) {
      const wait = Math.max(0, MIN_SPLASH_MS - (Date.now() - splashShownAt));
      if (wait > 0) {
        await new Promise((resolve) => setTimeout(resolve, wait));
      }
    }

    if (isQuitting() || win.isDestroyed()) return;

    win.show();
    if (devMode) {
      win.webContents.openDevTools({ mode: "bottom" });
    }
    if (splashWin && !splashWin.isDestroyed()) {
      splashWin.close();
    }
  }

  return {
    iconPng,
    hasIconPng,
    sendSplash,
    createSplashWindow,
    buildAppMenu,
    createMainWindow,
    getMainWin: () => mainWin,
    getSplashWin: () => splashWin,
    clearWindows: () => {
      mainWin = null;
      splashWin = null;
    },
    destroySplash: () => {
      if (splashWin && !splashWin.isDestroyed()) splashWin.destroy();
      splashWin = null;
    },
    destroyAll: () => {
      if (splashWin && !splashWin.isDestroyed()) splashWin.destroy();
      if (mainWin && !mainWin.isDestroyed()) mainWin.destroy();
    },
    setPendingForwardedSource: (sourceDir) => {
      pendingForwardedSource = sourceDir;
    },
    sendToMain: (channel, payload) => {
      if (mainWin && !mainWin.isDestroyed()) {
        mainWin.webContents.send(channel, payload);
      }
    },
  };
}

module.exports = {
  createWindowManager,
};
