"use strict";

const fs = require("fs");
const path = require("path");

function assertMainSender(ev, getMainWin, opts) {
  const mainWin = getMainWin();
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

function registerIpcHandlers({ ipcMain, dialog, shell, opts, getMainWin, backend, isQuitting }) {
  let pendingRestartPromise = null;

  ipcMain.handle("bromide:pick-folder", async (ev, optsPayload = {}) => {
    assertMainSender(ev, getMainWin, opts);
    const allowCreate = Boolean(optsPayload && optsPayload.allowCreate);
    const props = allowCreate ? ["openDirectory", "createDirectory"] : ["openDirectory"];
    const dialogOpts = {
      title:
        (optsPayload && typeof optsPayload.title === "string" && optsPayload.title) ||
        "Select Project Folder (Folder of Images)",
      properties: props,
    };
    if (optsPayload && typeof optsPayload.defaultPath === "string" && optsPayload.defaultPath.trim()) {
      dialogOpts.defaultPath = optsPayload.defaultPath.trim();
    }
    const mainWin = getMainWin();
    const res =
      mainWin && !mainWin.isDestroyed()
        ? await dialog.showOpenDialog(mainWin, dialogOpts)
        : await dialog.showOpenDialog(dialogOpts);
    return {
      cancelled: res.canceled,
      folderPath: res.filePaths?.[0] || null,
    };
  });

  ipcMain.handle("bromide:resolve-dropped-folder", (ev, rawPath) => {
    assertMainSender(ev, getMainWin, opts);
    if (typeof rawPath !== "string" || !rawPath.trim()) return null;
    try {
      const st = fs.statSync(rawPath);
      return st.isDirectory() ? rawPath : path.dirname(rawPath);
    } catch {
      return null;
    }
  });

  ipcMain.handle("bromide:reveal-path", (ev, rawPath) => {
    assertMainSender(ev, getMainWin, opts);
    if (typeof rawPath !== "string" || !rawPath.trim()) return { ok: false };
    try {
      const target = path.resolve(rawPath);
      if (fs.existsSync(target)) {
        shell.showItemInFolder(target);
        return { ok: true };
      }
      const parent = path.dirname(target);
      if (fs.existsSync(parent)) {
        shell.openPath(parent);
        return { ok: true };
      }
      return { ok: false };
    } catch {
      return { ok: false };
    }
  });

  ipcMain.handle("bromide:restart-backend", async (ev, rawDir) => {
    assertMainSender(ev, getMainWin, opts);
    if (!backend.isOwned()) {
      return { ok: false, error: "Attached to external backend" };
    }
    if (pendingRestartPromise) {
      return pendingRestartPromise;
    }
    pendingRestartPromise = (async () => {
      try {
        await backend.stopBackendTracked();
        if (isQuitting()) {
          return { ok: false, error: "Application is quitting." };
        }
        const sourceDir =
          typeof rawDir === "string" && rawDir.trim() ? rawDir.trim() : opts.sourceDir;
        await backend.ensureBackendRunning({ ...opts, sourceDir });
        return { ok: true };
      } catch (err) {
        await backend.stopBackendTracked();
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      } finally {
        pendingRestartPromise = null;
      }
    })();
    return pendingRestartPromise;
  });
}

module.exports = {
  registerIpcHandlers,
};
