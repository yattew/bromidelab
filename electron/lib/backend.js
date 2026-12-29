"use strict";

const { execFile, spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");
const {
  HEALTH_TIMEOUT_MS,
  STARTUP_TIMEOUT_MS,
  POLL_INTERVAL_MS,
  SIGKILL_GRACE_MS,
  PGID_POLL_MS,
  MAX_LINE_BUFFER_CHARS,
  MAX_LOG_LINE_CHARS,
  getCliArg,
} = require("./options");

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
  if (signal !== "SIGKILL" && proc && isProcRunning(proc)) {
    try {
      proc.kill(signal);
      return;
    } catch {
      // Fall through if proc already exited
    }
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

async function probeBackendReady(host, port) {
  return probeHealth(`http://${host}:${port}/api/health`);
}

function createBackendController({ electronDir, sendSplash, onCrash, isQuitting, getWindowSeq }) {
  let pyProc = null;
  let lastBackendPgid = null;
  let ownsBackend = false;
  let pendingStopPromise = null;
  let backendCrashListener = null;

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
      if (isQuitting()) return;
      const tail = recentLogs.slice(-10).join("\n").trim();
      onCrash({ code, signal, tail });
    };
    proc.once("exit", backendCrashListener);
  }

  function waitForBackendReady(proc, host, port, recentLogs, startSeq = getWindowSeq()) {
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
        if (isQuitting() || getWindowSeq() !== startSeq) {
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
        if (isQuitting() || getWindowSeq() !== startSeq) {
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
        if (isQuitting() || getWindowSeq() !== startSeq) {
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

  async function resolveStartupPort(opts) {
    const hasExplicitUiUrl = Boolean(getCliArg("ui-url") || process.env.BROMIDELAB_UI_URL);
    if (hasExplicitUiUrl) {
      return { alreadyProbed: false, backendUp: false };
    }
    const backendUp = await probeBackendReady(opts.host, opts.port);
    if (!backendUp) {
      const free = await isPortFree(opts.host, opts.port);
      if (!free) {
        const altPort = await findFreePort(opts.host);
        if (altPort > 0) {
          opts.port = altPort;
          opts.uiUrl = `http://${opts.host}:${altPort}/`;
          opts.uiOrigin = `http://${opts.host}:${altPort}`;
        }
      }
    }
    return { alreadyProbed: true, backendUp };
  }

  async function ensureBackendRunning({
    host,
    port,
    sourceDir,
    alreadyProbed = false,
    backendUp = false,
    startSeq = getWindowSeq(),
  }) {
    const isUp = alreadyProbed ? Boolean(backendUp) : await probeBackendReady(host, port);
    if (isQuitting() || getWindowSeq() !== startSeq) {
      return;
    }
    if (isUp) {
      ownsBackend = false;
      sendSplash("Attached to running BromideLab server…", 0.9);
      return;
    }

    ownsBackend = true;
    sendSplash("Starting BromideLab photochemical engine…", 0.12);

    const projectRoot = path.resolve(electronDir, "..");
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
      const pqEdge =
        { low: 960, medium: 1280, high: 1920 }[process.env.BROMIDELAB_PREVIEW_QUALITY || "medium"] ||
        1280;
      sendSplash(`Opening project (warming ${pqEdge} px cache in background)…`, 0.52);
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
    const spawnCwd =
      hasBundledPython && process.env.BROMIDELAB_CWD ? process.env.BROMIDELAB_CWD : projectRoot;

    const proc = spawn(spawnCmd, spawnArgs, {
      cwd: spawnCwd,
      env,
      detached: process.platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"],
    });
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
        sendSplash("Photochemical engine & denoiser ready", 0.85);
      }
    };

    attachLineReader(proc.stdout, handleOutputLine);
    attachLineReader(proc.stderr, handleOutputLine);

    try {
      await waitForBackendReady(proc, host, port, recentLogs, startSeq);
    } catch (err) {
      if (isQuitting() || getWindowSeq() !== startSeq) {
        return;
      }
      throw err;
    }
    if (!isQuitting() && getWindowSeq() === startSeq && ownsBackend && isProcRunning(proc)) {
      attachPostStartupCrashListener(proc, recentLogs);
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

  function stopBackendTracked() {
    if (!pendingStopPromise) {
      pendingStopPromise = stopBackend().finally(() => {
        pendingStopPromise = null;
      });
    }
    return pendingStopPromise;
  }

  return {
    resolveStartupPort,
    ensureBackendRunning,
    stopBackendTracked,
    waitForPendingStop: () => pendingStopPromise,
    isOwned: () => ownsBackend,
    hasLiveOwnedBackend: () => ownsBackend && (isProcRunning(pyProc) || isPgidAlive(lastBackendPgid)),
  };
}

module.exports = {
  createBackendController,
};
