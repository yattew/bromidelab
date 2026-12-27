"use strict";

const { contextBridge, ipcRenderer } = require("electron");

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
  pickFolder: () => ipcRenderer.invoke("bromide:pick-folder"),
  toggleDevTools: () => ipcRenderer.invoke("bromide:toggle-devtools"),
  getAppInfo: () => ipcRenderer.invoke("bromide:app-info"),
  setWindowAppearance: (opts) => ipcRenderer.invoke("bromide:set-window-appearance", opts),
  getAppearanceCapabilities: () => ipcRenderer.invoke("bromide:appearance-capabilities"),
  onSplashStatus: (callback) => {
    if (typeof callback !== "function") return () => {};
    const fn = (_ev, data) => callback(data);
    ipcRenderer.on("splash:status", fn);
    return () => ipcRenderer.removeListener("splash:status", fn);
  },
  onMenuOpenProject: (callback) => listenChannel("bromide:menu-open-project", callback),
  onMenuOpenSettings: (callback) => listenChannel("bromide:menu-open-settings", callback),
  onMenuUndo: (callback) => listenChannel("bromide:menu-undo", callback),
  onMenuRedo: (callback) => listenChannel("bromide:menu-redo", callback),
  onBackendCrashed: (callback) => {
    if (typeof callback !== "function") return () => {};
    const fn = (_ev, data) => callback(data);
    ipcRenderer.on("bromide:backend-crashed", fn);
    return () => ipcRenderer.removeListener("bromide:backend-crashed", fn);
  },
  restartBackend: (rawDir) => ipcRenderer.invoke("bromide:restart-backend", rawDir),
});
