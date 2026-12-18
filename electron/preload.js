"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("bromideDesktop", {
  isElectron: true,
  pickFolder: () => ipcRenderer.invoke("bromide:pick-folder"),
  toggleDevTools: () => ipcRenderer.invoke("bromide:toggle-devtools"),
  getAppInfo: () => ipcRenderer.invoke("bromide:app-info"),
  onSplashStatus: (callback) => {
    if (typeof callback !== "function") return () => {};
    const fn = (_ev, data) => callback(data);
    ipcRenderer.on("splash:status", fn);
    return () => ipcRenderer.removeListener("splash:status", fn);
  },
  onMenuOpenProject: (callback) => {
    if (typeof callback !== "function") return () => {};
    const fn = () => callback();
    ipcRenderer.on("bromide:menu-open-project", fn);
    return () => ipcRenderer.removeListener("bromide:menu-open-project", fn);
  },
});
