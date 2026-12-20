"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("bromideDesktop", {
  onSplashStatus: (callback) => {
    if (typeof callback !== "function") return () => {};
    const fn = (_ev, data) => callback(data);
    ipcRenderer.on("splash:status", fn);
    return () => ipcRenderer.removeListener("splash:status", fn);
  },
});
