/**
 * PromptShield AI — Manifest V3 Background Service Worker
 * Handles REST API communication with the local PromptShield FastAPI service.
 * Enforces strict sender verification, config allowlisting, and per-tab/origin session isolation.
 */

const DEFAULT_CONFIG = {
  enabled: true,
  apiBaseUrl: "http://127.0.0.1:8000",
  securityLevel: "BALANCED", // STRICT, BALANCED, PERMISSIVE
  autoMask: false,
  failClosed: true,
  stats: {
    promptsScanned: 0,
    promptsMasked: 0,
    entitiesProtected: 0,
    risksAverted: 0,
    fastPassedPrompts: 0,
  },
};

const ALLOWED_SECURITY_LEVELS = new Set(["STRICT", "BALANCED", "PERMISSIVE"]);
const LOOPBACK_URL_RE = /^http:\/\/(?:127\.0\.0\.1|localhost)(?::(\d{1,5}))?$/;
const SESSION_TTL_MS = 60 * 60 * 1000; // 1 hour
const SESSION_ID_RE = /^[A-Za-z0-9_.:-]{1,128}$/;

// In-memory fallback registry for per-(tabId, origin) session binding
const tabSessionRegistry = new Map();

function isValidLoopbackBaseUrl(url) {
  if (typeof url !== "string") return false;
  const trimmed = url.trim().replace(/\/+$/, "");
  const m = LOOPBACK_URL_RE.exec(trimmed);
  if (!m) return false;
  if (m[1]) {
    const port = Number(m[1]);
    if (!Number.isInteger(port) || port < 1 || port > 65535) return false;
  }
  return true;
}

function isExtensionPageSender(sender) {
  if (!sender || sender.id !== chrome.runtime.id) return false;
  if (sender.tab) return false;
  const extPrefix = chrome.runtime.getURL("");
  return typeof sender.url === "string" && sender.url.startsWith(extPrefix);
}

function getSenderScopeKey(sender) {
  if (!sender || sender.id !== chrome.runtime.id) return null;
  if (isExtensionPageSender(sender)) {
    return "extension:popup";
  }
  const rawUrl = sender.url || sender.origin;
  if (!sender.tab || typeof sender.tab.id !== "number" || typeof rawUrl !== "string") {
    return null;
  }
  try {
    const u = new URL(rawUrl);
    if (u.protocol === "file:") {
      return `tab:${sender.tab.id}:file://`;
    }
    if (u.protocol === "http:" || u.protocol === "https:") {
      return `tab:${sender.tab.id}:${u.origin}`;
    }
  } catch (_) {
    return null;
  }
  return null;
}

async function bindSessionForScope(scopeKey, sessionId) {
  if (!scopeKey || !sessionId || !SESSION_ID_RE.test(sessionId)) return;
  const record = { sessionId, updatedAt: Date.now() };
  tabSessionRegistry.set(scopeKey, record);
  if (chrome.storage?.session) {
    try {
      await chrome.storage.session.set({ [`ps_sess_${scopeKey}`]: record });
    } catch (_) {}
  }
}

async function getSessionForScope(scopeKey) {
  if (!scopeKey) return null;
  let record = tabSessionRegistry.get(scopeKey);
  if (!record && chrome.storage?.session) {
    try {
      const stored = await chrome.storage.session.get([`ps_sess_${scopeKey}`]);
      record = stored?.[`ps_sess_${scopeKey}`];
      if (record) tabSessionRegistry.set(scopeKey, record);
    } catch (_) {}
  }
  if (!record) return null;
  if (Date.now() - record.updatedAt > SESSION_TTL_MS) {
    tabSessionRegistry.delete(scopeKey);
    if (chrome.storage?.session) {
      try {
        await chrome.storage.session.remove([`ps_sess_${scopeKey}`]);
      } catch (_) {}
    }
    return null;
  }
  return record.sessionId;
}

async function clearSessionsForTab(tabId) {
  const prefix = `tab:${tabId}:`;
  for (const key of Array.from(tabSessionRegistry.keys())) {
    if (key.startsWith(prefix)) {
      tabSessionRegistry.delete(key);
    }
  }
  if (chrome.storage?.session) {
    try {
      const all = await chrome.storage.session.get(null);
      const toRemove = Object.keys(all).filter((k) => k.startsWith(`ps_sess_${prefix}`));
      if (toRemove.length > 0) {
        await chrome.storage.session.remove(toRemove);
      }
    } catch (_) {}
  }
}

if (chrome.tabs?.onRemoved) {
  chrome.tabs.onRemoved.addListener((tabId) => {
    clearSessionsForTab(tabId);
  });
}

if (chrome.tabs?.onUpdated) {
  chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
    if (changeInfo.url) {
      // Clear previous origin's session bindings when navigating
      clearSessionsForTab(tabId);
    }
  });
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeoutId);
  }
}

// Initialize default settings on install and scrub legacy cross-site session IDs
chrome.runtime.onInstalled.addListener(async () => {
  const current = await chrome.storage.local.get(null);
  if ("lastSessionId" in current) {
    await chrome.storage.local.remove(["lastSessionId"]);
  }
  const safeBaseUrl = isValidLoopbackBaseUrl(current.apiBaseUrl)
    ? current.apiBaseUrl.trim().replace(/\/+$/, "")
    : DEFAULT_CONFIG.apiBaseUrl;
  const safeLevel = ALLOWED_SECURITY_LEVELS.has(current.securityLevel)
    ? current.securityLevel
    : DEFAULT_CONFIG.securityLevel;

  const updated = {
    ...DEFAULT_CONFIG,
    ...current,
    apiBaseUrl: safeBaseUrl,
    securityLevel: safeLevel,
  };
  delete updated.lastSessionId;
  updated.stats = { ...DEFAULT_CONFIG.stats, ...(current.stats || {}) };
  await chrome.storage.local.set(updated);
  updateBadge(updated.enabled);
});

if (chrome.runtime?.onStartup) {
  chrome.runtime.onStartup.addListener(async () => {
    const current = await chrome.storage.local.get(["enabled"]);
    updateBadge(current.enabled !== false);
  });
}

// Update extension icon badge
function updateBadge(enabled) {
  if (enabled) {
    chrome.action.setBadgeText({ text: "ON" });
    chrome.action.setBadgeBackgroundColor({ color: "#10b981" });
  } else {
    chrome.action.setBadgeText({ text: "OFF" });
    chrome.action.setBadgeBackgroundColor({ color: "#64748b" });
  }
}

// Listen for messages from verified content scripts and popup UI
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!sender || sender.id !== chrome.runtime.id) {
    return false;
  }
  if (!message || typeof message !== "object" || typeof message.type !== "string") {
    sendResponse({ success: false, error: "Invalid message format" });
    return false;
  }

  const type = message.type;
  const payload = (message.payload && typeof message.payload === "object" && !Array.isArray(message.payload))
    ? message.payload
    : {};
  const scopeKey = getSenderScopeKey(sender);
  const fromPopup = isExtensionPageSender(sender);

  if (!scopeKey) {
    sendResponse({ success: false, error: "Untrusted message sender" });
    return false;
  }

  (async () => {
    try {
      const config = await chrome.storage.local.get(null);
      const baseUrl = isValidLoopbackBaseUrl(config.apiBaseUrl)
        ? config.apiBaseUrl.trim().replace(/\/+$/, "")
        : DEFAULT_CONFIG.apiBaseUrl;

      switch (type) {
        case "GET_CONFIG": {
          if (fromPopup) {
            sendResponse({
              success: true,
              data: {
                enabled: config.enabled !== false,
                securityLevel: ALLOWED_SECURITY_LEVELS.has(config.securityLevel)
                  ? config.securityLevel
                  : "BALANCED",
                autoMask: Boolean(config.autoMask),
                failClosed: config.failClosed !== false,
                stats: config.stats || DEFAULT_CONFIG.stats,
              },
            });
          } else {
            // Minimal least-privilege config for content scripts
            sendResponse({
              success: true,
              data: {
                enabled: config.enabled !== false,
                securityLevel: ALLOWED_SECURITY_LEVELS.has(config.securityLevel)
                  ? config.securityLevel
                  : "BALANCED",
                autoMask: Boolean(config.autoMask),
                failClosed: config.failClosed !== false,
              },
            });
          }
          break;
        }

        case "SET_CONFIG": {
          if (!fromPopup) {
            sendResponse({ success: false, error: "Unauthorized configuration update" });
            return;
          }
          if (!payload || typeof payload !== "object") {
            sendResponse({ success: false, error: "Invalid configuration payload" });
            return;
          }

          const sanitizedUpdate = {};
          if (typeof payload.enabled === "boolean") {
            sanitizedUpdate.enabled = payload.enabled;
          }
          if (typeof payload.autoMask === "boolean") {
            sanitizedUpdate.autoMask = payload.autoMask;
          }
          if (typeof payload.failClosed === "boolean") {
            sanitizedUpdate.failClosed = payload.failClosed;
          }
          if (typeof payload.securityLevel === "string") {
            const lvl = payload.securityLevel.trim().toUpperCase();
            if (!ALLOWED_SECURITY_LEVELS.has(lvl)) {
              sendResponse({ success: false, error: "Invalid securityLevel" });
              return;
            }
            sanitizedUpdate.securityLevel = lvl;
          }
          if (payload.apiBaseUrl !== undefined) {
            if (!isValidLoopbackBaseUrl(payload.apiBaseUrl)) {
              sendResponse({ success: false, error: "apiBaseUrl must be a local loopback HTTP URL" });
              return;
            }
            sanitizedUpdate.apiBaseUrl = payload.apiBaseUrl.trim().replace(/\/+$/, "");
          }

          if (Object.keys(sanitizedUpdate).length > 0) {
            await chrome.storage.local.set(sanitizedUpdate);
            if (typeof sanitizedUpdate.enabled === "boolean") {
              updateBadge(sanitizedUpdate.enabled);
            }
          }
          sendResponse({ success: true });
          break;
        }

        case "CHECK_HEALTH": {
          try {
            const res = await fetchWithTimeout(`${baseUrl}/health`, {}, 3000);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            sendResponse({ success: true, data });
          } catch (err) {
            sendResponse({ success: false, error: "Failed to connect to PromptShield backend" });
          }
          break;
        }

        case "RECORD_FAST_PASS": {
          const stats = config.stats || { ...DEFAULT_CONFIG.stats };
          stats.promptsScanned = (stats.promptsScanned || 0) + 1;
          stats.fastPassedPrompts = (stats.fastPassedPrompts || 0) + 1;
          await chrome.storage.local.set({ stats });
          sendResponse({ success: true });
          break;
        }

        case "ANALYZE_PROMPT": {
          if (config.enabled === false && !fromPopup) {
            sendResponse({ success: true, bypassed: true });
            return;
          }
          if (typeof payload.prompt !== "string" || !payload.prompt.trim() || payload.prompt.length > 100000) {
            sendResponse({ success: false, error: "Invalid prompt payload" });
            return;
          }

          try {
            const res = await fetchWithTimeout(
              `${baseUrl}/analyze`,
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  prompt: payload.prompt,
                  security_level: ALLOWED_SECURITY_LEVELS.has(config.securityLevel)
                    ? config.securityLevel
                    : "BALANCED",
                }),
              },
              45000
            );

            if (!res.ok) throw new Error(`HTTP error ${res.status}`);
            const data = await res.json();

            const stats = config.stats || { ...DEFAULT_CONFIG.stats };
            stats.promptsScanned = (stats.promptsScanned || 0) + 1;
            if (data.detected_entities && data.detected_entities.length > 0) {
              stats.risksAverted = (stats.risksAverted || 0) + 1;
            }
            await chrome.storage.local.set({ stats });

            sendResponse({ success: true, data });
          } catch (err) {
            sendResponse({ success: false, error: err.message });
          }
          break;
        }

        case "SANITIZE_PROMPT": {
          if (typeof payload.prompt !== "string" || !payload.prompt.trim() || payload.prompt.length > 100000) {
            sendResponse({ success: false, error: "Invalid prompt payload" });
            return;
          }
          const approvedIds = Array.isArray(payload.approved_entity_ids)
            ? payload.approved_entity_ids.filter((x) => typeof x === "string" && x.length <= 512).slice(0, 500)
            : [];
          const maskedIds = Array.isArray(payload.masked_entity_ids)
            ? payload.masked_entity_ids.filter((x) => typeof x === "string" && x.length <= 512).slice(0, 500)
            : [];

          const boundSessionId = await getSessionForScope(scopeKey);
          const requestedSid =
            typeof payload.session_id === "string" && SESSION_ID_RE.test(payload.session_id)
              ? payload.session_id
              : boundSessionId;

          try {
            const res = await fetchWithTimeout(
              `${baseUrl}/sanitize`,
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  prompt: payload.prompt,
                  session_id: requestedSid || undefined,
                  security_level: ALLOWED_SECURITY_LEVELS.has(config.securityLevel)
                    ? config.securityLevel
                    : "BALANCED",
                  approved_entity_ids: approvedIds,
                  masked_entity_ids: maskedIds,
                }),
              },
              45000
            );

            if (!res.ok) throw new Error(`HTTP error ${res.status}`);
            const data = await res.json();

            const stats = config.stats || { ...DEFAULT_CONFIG.stats };
            stats.promptsMasked = (stats.promptsMasked || 0) + 1;
            stats.entitiesProtected = (stats.entitiesProtected || 0) + (data.masked_count || 0);
            await chrome.storage.local.set({ stats });

            if (data.session_id) {
              await bindSessionForScope(scopeKey, data.session_id);
            }

            sendResponse({ success: true, data });
          } catch (err) {
            sendResponse({ success: false, error: err.message });
          }
          break;
        }

        case "RESTORE_RESPONSE": {
          if (typeof payload.llm_response !== "string" || payload.llm_response.length > 200000) {
            sendResponse({ success: false, error: "Invalid llm_response payload" });
            return;
          }

          // Strictly enforce tab+origin session binding: a webpage can only restore its own bound session
          const boundSessionId = await getSessionForScope(scopeKey);
          if (!boundSessionId) {
            sendResponse({ success: false, error: "No active session ID bound to this tab/origin" });
            return;
          }
          if (payload.session_id && payload.session_id !== boundSessionId) {
            sendResponse({ success: false, error: "Session ID mismatch for this origin" });
            return;
          }

          try {
            const res = await fetchWithTimeout(
              `${baseUrl}/restore`,
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  llm_response: payload.llm_response,
                  session_id: boundSessionId,
                  allow_all_restoration: false,
                }),
              },
              15000
            );

            if (!res.ok) throw new Error(`HTTP error ${res.status}`);
            const data = await res.json();
            sendResponse({ success: true, data });
          } catch (err) {
            sendResponse({ success: false, error: err.message });
          }
          break;
        }

        default:
          sendResponse({ success: false, error: `Unknown message type` });
      }
    } catch (fatalError) {
      sendResponse({ success: false, error: "Internal extension error" });
    }
  })();

  return true; // Keep message channel open for async response
});
