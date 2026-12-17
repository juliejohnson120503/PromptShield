/**
 * PromptShield AI — Popup UI Controller
 * Manages user preferences, server health checks, and in-popup quick sandbox.
 */

document.addEventListener("DOMContentLoaded", async () => {
  // DOM Elements
  const masterToggle = document.getElementById("masterToggle");
  const autoMaskToggle = document.getElementById("autoMaskToggle");
  const failClosedToggle = document.getElementById("failClosedToggle");
  const backendStatus = document.getElementById("backendStatus");
  const statusText = document.getElementById("statusText");
  const levelBtns = document.querySelectorAll(".level-btn");
  const statScanned = document.getElementById("statScanned");
  const statProtected = document.getElementById("statProtected");
  const statRisks = document.getElementById("statRisks");
  const testInput = document.getElementById("testInput");
  const testScanBtn = document.getElementById("testScanBtn");
  const testClearBtn = document.getElementById("testClearBtn");
  const testOutputArea = document.getElementById("testOutputArea");
  const testRiskBadge = document.getElementById("testRiskBadge");
  const testLatency = document.getElementById("testLatency");
  const testSanitizedText = document.getElementById("testSanitizedText");
  const testDecisionsList = document.getElementById("testDecisionsList");

  function sendMessageSafe(message, callback) {
    try {
      chrome.runtime.sendMessage(message, (response) => {
        if (chrome.runtime?.lastError) {
          if (callback) callback({ success: false, error: chrome.runtime.lastError.message });
          return;
        }
        if (callback) callback(response);
      });
    } catch (err) {
      if (callback) callback({ success: false, error: err?.message || "Extension messaging error" });
    }
  }

  // 1. Load Current Configuration from Background
  sendMessageSafe({ type: "GET_CONFIG" }, (response) => {
    if (response && response.success && response.data) {
      const cfg = response.data;
      masterToggle.checked = cfg.enabled !== false;
      if (autoMaskToggle) autoMaskToggle.checked = Boolean(cfg.autoMask);
      if (failClosedToggle) failClosedToggle.checked = cfg.failClosed !== false;
      updateLevelUI(cfg.securityLevel || "BALANCED");
      updateStatsUI(cfg.stats);
    }
  });

  // 2. Perform Backend Health Check
  checkBackendHealth();

  function checkBackendHealth() {
    backendStatus.className = "status-pill status-checking";
    statusText.textContent = "Checking...";

    sendMessageSafe({ type: "CHECK_HEALTH" }, (response) => {
      if (response && response.success) {
        backendStatus.className = "status-pill status-online";
        statusText.textContent = "Backend Active";
      } else {
        backendStatus.className = "status-pill status-offline";
        statusText.textContent = "Offline (start server)";
        backendStatus.title = "Ensure 'python run_server.py' is running on port 8000";
      }
    });
  }

  // 3. Master Toggle Handler
  masterToggle.addEventListener("change", (e) => {
    const enabled = e.target.checked;
    sendMessageSafe({
      type: "SET_CONFIG",
      payload: { enabled },
    });
  });

  if (autoMaskToggle) {
    autoMaskToggle.addEventListener("change", (e) => {
      sendMessageSafe({
        type: "SET_CONFIG",
        payload: { autoMask: e.target.checked },
      });
    });
  }

  if (failClosedToggle) {
    failClosedToggle.addEventListener("change", (e) => {
      sendMessageSafe({
        type: "SET_CONFIG",
        payload: { failClosed: e.target.checked },
      });
    });
  }

  // 4. Security Level Selection
  levelBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const level = btn.getAttribute("data-level");
      updateLevelUI(level);
      sendMessageSafe({
        type: "SET_CONFIG",
        payload: { securityLevel: level },
      });
    });
  });

  function updateLevelUI(activeLevel) {
    levelBtns.forEach((b) => {
      if (b.getAttribute("data-level") === activeLevel) {
        b.classList.add("active");
      } else {
        b.classList.remove("active");
      }
    });
  }

  function updateStatsUI(stats) {
    if (!stats) return;
    statScanned.textContent = stats.promptsScanned || 0;
    statProtected.textContent = stats.entitiesProtected || 0;
    statRisks.textContent = stats.risksAverted || 0;
  }

  // 5. In-Popup Quick Tester (Live Sandbox)
  testScanBtn.addEventListener("click", async () => {
    const text = testInput.value.trim();
    if (!text) {
      testInput.focus();
      return;
    }

    testScanBtn.disabled = true;
    testScanBtn.textContent = "Scanning...";
    const startTime = performance.now();

    sendMessageSafe(
      { type: "ANALYZE_PROMPT", payload: { prompt: text } },
      (analyzeRes) => {
        sendMessageSafe(
          { type: "SANITIZE_PROMPT", payload: { prompt: text } },
          (sanitizeRes) => {
            testScanBtn.disabled = false;
            testScanBtn.innerHTML = `
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="8"></circle>
                <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
              </svg>
              Analyze & Mask
            `;

            const latency = Math.round(performance.now() - startTime);
            renderTestResults(analyzeRes, sanitizeRes, latency);

            // Refresh stats
            sendMessageSafe({ type: "GET_CONFIG" }, (r) => {
              if (r && r.data) updateStatsUI(r.data.stats);
            });
          }
        );
      }
    );
  });

  testClearBtn.addEventListener("click", () => {
    testInput.value = "";
    testOutputArea.classList.add("hidden");
    testInput.focus();
  });

  function renderTestResults(analyzeRes, sanitizeRes, latency) {
    testOutputArea.classList.remove("hidden");
    testLatency.textContent = `${latency} ms`;

    // 1. Risk Badge
    let riskLevel = "LOW";
    let riskScore = 0;
    let policies = [];

    if (analyzeRes && analyzeRes.success && analyzeRes.data) {
      const raw = analyzeRes.data.overall_risk_score || 0;
      riskScore = raw <= 1.0 ? Math.round(raw * 100) : Math.round(raw);
      policies = analyzeRes.data.entity_policies || [];
      const hasHigh = policies.some(
        p => p.decision === "BLOCK" || p.entity_type === "PASSWORD" || p.entity_type === "API_KEY" || p.entity_type === "CREDIT_CARD"
      );
      if (hasHigh || riskScore >= 70) riskLevel = "HIGH";
      else if (riskScore >= 35 || policies.some(p => p.decision === "MASK" || p.decision === "REVIEW")) riskLevel = "MEDIUM";
      else riskLevel = "LOW";
    }

    testRiskBadge.className = `risk-badge risk-${riskLevel.toLowerCase()}`;
    testRiskBadge.textContent = `${riskLevel} RISK (${Math.round(riskScore)}/100)`;

    // 2. Sanitized Prompt
    if (sanitizeRes && sanitizeRes.success && sanitizeRes.data) {
      if (sanitizeRes.data.is_blocked) {
        testSanitizedText.textContent = `[BLOCKED BY POLICY] ${sanitizeRes.data.block_reason || "Transmission prohibited."}`;
      } else {
        testSanitizedText.textContent = sanitizeRes.data.sanitized_prompt;
      }
    } else {
      testSanitizedText.textContent = "(Could not sanitize prompt — check backend server)";
    }

    // 3. Decisions List
    testDecisionsList.replaceChildren();
    if (policies.length === 0) {
      const emptySpan = document.createElement("span");
      emptySpan.style.color = "#94a3b8";
      emptySpan.style.fontSize = "11px";
      emptySpan.textContent = "No sensitive entities detected — safe to transmit.";
      testDecisionsList.appendChild(emptySpan);
    } else {
      policies.forEach((p) => {
        const item = document.createElement("div");
        item.className = "decision-item";

        let pillClass = "pill-review";
        if (p.decision === "BLOCK") pillClass = "pill-block";
        else if (p.decision === "MASK") pillClass = "pill-mask";
        else if (p.decision === "RETAIN") pillClass = "pill-retain";

        const labelSpan = document.createElement("span");
        const strongName = document.createElement("strong");
        strongName.textContent = String(p.entity_text || "");
        labelSpan.appendChild(strongName);
        labelSpan.append(` (${String(p.entity_type || "UNKNOWN")})`);

        const pillSpan = document.createElement("span");
        pillSpan.className = `decision-pill ${pillClass}`;
        pillSpan.textContent = String(p.decision || "");

        item.appendChild(labelSpan);
        item.appendChild(pillSpan);
        testDecisionsList.appendChild(item);
      });
    }
  }
});
