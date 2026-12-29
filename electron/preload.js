"use strict";

const { contextBridge, ipcRenderer, webUtils } = require("electron");

function listenChannel(channel, callback) {
  if (typeof callback !== "function") return () => {};
  const fn = (_ev, data) => callback(data);
  ipcRenderer.on(channel, fn);
  return () => ipcRenderer.removeListener(channel, fn);
}

contextBridge.exposeInMainWorld("bromideDesktop", {
  isElectron: true,
  isMac: process.platform === "darwin",
  platform: process.platform,
  pickFolder: (opts) => ipcRenderer.invoke("bromide:pick-folder", opts),
  resolveDroppedFolder: (filePath) => ipcRenderer.invoke("bromide:resolve-dropped-folder", filePath),
  revealPath: (targetPath) => ipcRenderer.invoke("bromide:reveal-path", targetPath),
  getPathForFile: (file) => {
    try { return webUtils && typeof webUtils.getPathForFile === "function" ? webUtils.getPathForFile(file) : (file?.path || ""); }
    catch { return file?.path || ""; }
  },
  onMenuOpenProject: (callback) => listenChannel("bromide:menu-open-project", callback),
  onMenuOpenSettings: (callback) => listenChannel("bromide:menu-open-settings", callback),
  onMenuUndo: (callback) => listenChannel("bromide:menu-undo", callback),
  onMenuRedo: (callback) => listenChannel("bromide:menu-redo", callback),
  onMenuCopy: (callback) => listenChannel("bromide:menu-copy", callback),
  onMenuPaste: (callback) => listenChannel("bromide:menu-paste", callback),
  onBackendCrashed: (callback) => listenChannel("bromide:backend-crashed", callback),
  restartBackend: (rawDir) => ipcRenderer.invoke("bromide:restart-backend", rawDir),
});
