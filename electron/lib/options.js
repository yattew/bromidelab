"use strict";

const fs = require("fs");
const path = require("path");

const HEALTH_TIMEOUT_MS = 800;
const STARTUP_TIMEOUT_MS = 90_000;
const POLL_INTERVAL_MS = 250;
const MIN_SPLASH_MS = 1000;
const SIGKILL_GRACE_MS = 4000;
const PGID_POLL_MS = 100;
const MAX_LINE_BUFFER_CHARS = 16 * 1024;
const MAX_LOG_LINE_CHARS = 1024;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);

function readAppVersion(electronDir) {
  if (process.env.BROMIDELAB_VERSION && process.env.BROMIDELAB_VERSION.trim()) {
    return process.env.BROMIDELAB_VERSION.trim();
  }
  const candidates = [
    path.resolve(electronDir, "..", "VERSION"),
    path.resolve(electronDir, "..", "..", "VERSION"),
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

module.exports = {
  HEALTH_TIMEOUT_MS,
  STARTUP_TIMEOUT_MS,
  POLL_INTERVAL_MS,
  MIN_SPLASH_MS,
  SIGKILL_GRACE_MS,
  PGID_POLL_MS,
  MAX_LINE_BUFFER_CHARS,
  MAX_LOG_LINE_CHARS,
  LOOPBACK_HOSTS,
  readAppVersion,
  getCliArg,
  parseOptions,
};
