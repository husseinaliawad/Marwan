const state = {
  users: [],
  metrics: null,
  sampleEvents: [],
  verifyEvents: [],
  continuousTimer: null,
  lastContinuousPayload: "",
};

const API_BASE = window.location.origin;
const SAMPLE_MIN_EVENTS = 8;
const CONTINUOUS_INTERVAL_MS = 10000;

const els = {};

document.addEventListener("DOMContentLoaded", () => {
  cacheElements();
  bindNavigation();
  bindForms();
  bindCapture("sample");
  bindCapture("verify");
  document.getElementById("apiBaseLabel").textContent = API_BASE;
  refreshAll();
});

function cacheElements() {
  [
    "notice",
    "refreshButton",
    "trainButton",
    "apiStatusDot",
    "apiStatusText",
    "viewTitle",
    "userCount",
    "sampleTotal",
    "selectedModel",
    "trainingTime",
    "accuracyValue",
    "alertCount",
    "modelTableBody",
    "userTableBody",
    "attemptTableBody",
    "sampleUser",
    "verifyUser",
    "samplePhrase",
    "verifyPhrase",
    "sampleTypingArea",
    "verifyTypingArea",
    "sampleEventCount",
    "verifyEventCount",
    "sampleLatency",
    "sampleMatch",
    "verifyScoreMini",
    "continuousStatus",
    "sampleEventLog",
    "verificationResult",
    "resultModel",
    "resultScore",
    "resultDrift",
    "continuousToggle",
  ].forEach((id) => {
    els[id] = document.getElementById(id);
  });
}

function bindNavigation() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      const view = button.dataset.view;
      document.querySelectorAll(".nav-item").forEach((item) => item.classList.remove("active"));
      document.querySelectorAll(".view").forEach((panel) => panel.classList.remove("active"));
      button.classList.add("active");
      document.getElementById(view).classList.add("active");
      els.viewTitle.textContent = button.textContent.trim();
      requestAnimationFrame(drawAllCharts);
    });
  });

  els.refreshButton.addEventListener("click", refreshAll);
  els.trainButton.addEventListener("click", trainModels);
}

function bindForms() {
  document.getElementById("registerForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const formElement = event.currentTarget;
    const form = new FormData(formElement);
    await runAction("Registering user", async () => {
      const payload = {
        username: String(form.get("username")).trim(),
        full_name: String(form.get("full_name") || "").trim() || null,
      };
      const data = await apiPost("/register", payload);
      showNotice(data.message || "User registered.");
      resetFormFields(formElement);
      await refreshAll();
    });
  });

  document.getElementById("sampleForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = buildSamplePayload("sample");
    if (!payload) return;
    await runAction("Submitting sample", async () => {
      const data = await apiPost("/collect-sample", payload);
      showNotice(data.message || "Sample collected.");
      resetCapture("sample");
      await refreshAll();
    });
  });

  document.getElementById("verifyForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    await verifyNow(false);
  });

  document.getElementById("resetSampleButton").addEventListener("click", () => resetCapture("sample"));
  document.getElementById("resetVerifyButton").addEventListener("click", () => resetCapture("verify"));
  els.continuousToggle.addEventListener("change", toggleContinuousAuth);
}

function bindCapture(kind) {
  const area = kind === "sample" ? els.sampleTypingArea : els.verifyTypingArea;
  area.addEventListener("keydown", (event) => recordEvent(kind, event, "keydown"));
  area.addEventListener("keyup", (event) => recordEvent(kind, event, "keyup"));
  area.addEventListener("input", () => updateCaptureStats(kind));
}

function recordEvent(kind, keyboardEvent, eventType) {
  if (keyboardEvent.isComposing) return;
  const target = kind === "sample" ? state.sampleEvents : state.verifyEvents;
  target.push({
    key: printableKey(keyboardEvent.key),
    code: keyboardEvent.code || keyboardEvent.key,
    event_type: eventType,
    timestamp: Number(performance.now().toFixed(3)),
  });
  updateCaptureStats(kind);
}

function printableKey(key) {
  if (key === " ") return "Space";
  return key.length > 24 ? key.slice(0, 24) : key;
}

function updateCaptureStats(kind) {
  const events = kind === "sample" ? state.sampleEvents : state.verifyEvents;
  const area = kind === "sample" ? els.sampleTypingArea : els.verifyTypingArea;
  const phrase = kind === "sample" ? els.samplePhrase.value : els.verifyPhrase.value;
  const avgDwell = calculateAverageDwell(events);
  const match = phraseMatch(area.value, phrase);

  if (kind === "sample") {
    els.sampleEventCount.textContent = String(events.length);
    els.sampleLatency.textContent = avgDwell ? String(Math.round(avgDwell)) : "--";
    els.sampleMatch.textContent = `${Math.round(match * 100)}%`;
    els.sampleEventLog.textContent = formatEventLog(events);
  } else {
    els.verifyEventCount.textContent = String(events.length);
  }
}

function calculateAverageDwell(events) {
  const downByCode = new Map();
  const dwells = [];
  events.forEach((event) => {
    if (event.event_type === "keydown") {
      downByCode.set(event.code, event.timestamp);
    } else if (downByCode.has(event.code)) {
      const dwell = event.timestamp - downByCode.get(event.code);
      if (dwell >= 0 && dwell < 5000) dwells.push(dwell);
      downByCode.delete(event.code);
    }
  });
  if (!dwells.length) return 0;
  return dwells.reduce((sum, value) => sum + value, 0) / dwells.length;
}

function phraseMatch(actual, expected) {
  if (!expected.length) return 0;
  let matches = 0;
  const max = Math.max(actual.length, expected.length);
  for (let index = 0; index < max; index += 1) {
    if (actual[index] === expected[index]) matches += 1;
  }
  return Math.min(1, matches / expected.length);
}

function formatEventLog(events) {
  if (!events.length) return "No events captured.";
  return events
    .slice(-80)
    .map((event, index) => {
      const number = String(Math.max(1, events.length - 79) + index).padStart(3, "0");
      return `${number}  ${event.event_type.padEnd(7)}  ${event.code.padEnd(14)}  ${String(event.timestamp.toFixed(1)).padStart(9)} ms`;
    })
    .join("\n");
}

function buildSamplePayload(kind) {
  const username = kind === "sample" ? els.sampleUser.value : els.verifyUser.value;
  const phrase = kind === "sample" ? els.samplePhrase.value.trim() : els.verifyPhrase.value.trim();
  const events = kind === "sample" ? state.sampleEvents : state.verifyEvents;
  const area = kind === "sample" ? els.sampleTypingArea : els.verifyTypingArea;
  const typedText = area.value;

  if (!username) {
    showNotice("Select a registered user first.", true);
    return null;
  }
  if (!phrase) {
    showNotice("Enter a phrase before submitting.", true);
    return null;
  }
  if (kind === "verify" && typedText !== phrase) {
    showNotice("The typed phrase does not match the required phrase.", true);
    renderVerificationError("Phrase mismatch");
    return null;
  }
  if (kind === "verify" && !selectedUserHasSamples(username)) {
    showNotice("User profile not found. Please enroll the user first.", true);
    renderVerificationError("User profile not found. Please enroll the user first.");
    return null;
  }
  if (!typedText.trim() || events.length < SAMPLE_MIN_EVENTS) {
    showNotice("Not enough keystroke timing data.", true);
    if (kind === "verify") renderVerificationError("Not enough keystroke timing data.");
    return null;
  }
  return { username, phrase, typed_text: typedText, events: events.map((event) => ({ ...event })) };
}

function resetCapture(kind) {
  if (kind === "sample") {
    state.sampleEvents = [];
    els.sampleTypingArea.value = "";
    updateCaptureStats("sample");
  } else {
    state.verifyEvents = [];
    state.lastContinuousPayload = "";
    els.verifyTypingArea.value = "";
    els.verifyScoreMini.textContent = "--";
    updateCaptureStats("verify");
  }
}

async function refreshAll() {
  await runAction("Refreshing data", async () => {
    const [users, metrics] = await Promise.all([
      apiGet("/users"),
      apiGet("/metrics"),
    ]);
    setApiStatus(true);
    state.users = users.users || [];
    state.metrics = metrics;
    renderUsers();
    renderMetrics();
    drawAllCharts();
  }, false);
}

async function trainModels() {
  await runAction("Training models", async () => {
    els.trainButton.disabled = true;
    const data = await apiPost("/train", { force: false });
    showNotice(data.message || "Training completed.");
    await refreshAll();
  });
  els.trainButton.disabled = false;
}

async function verifyNow(isContinuous) {
  const payload = buildSamplePayload("verify");
  if (!payload) return;
  const signature = JSON.stringify(payload);
  if (isContinuous && signature === state.lastContinuousPayload) return;
  state.lastContinuousPayload = signature;

  await runAction(isContinuous ? "Running continuous verification" : "Verifying identity", async () => {
    const result = await apiPost("/verify", payload);
    renderVerificationResult(result);
    if (!isContinuous) {
      showNotice(result.decision === "Genuine User" ? "Genuine User." : "Impersonation Detected.", result.decision !== "Genuine User");
    }
    await refreshAll();
  }, !isContinuous);
}

function toggleContinuousAuth() {
  window.clearInterval(state.continuousTimer);
  state.continuousTimer = null;
  els.continuousStatus.textContent = els.continuousToggle.checked ? "armed" : "idle";
  if (!els.continuousToggle.checked) return;
  state.continuousTimer = window.setInterval(() => {
    if (state.verifyEvents.length >= SAMPLE_MIN_EVENTS) {
      els.continuousStatus.textContent = "checking";
      verifyNow(true)
        .then(() => {
          els.continuousStatus.textContent = "armed";
        })
        .catch(() => {
          els.continuousStatus.textContent = "error";
        });
    }
  }, CONTINUOUS_INTERVAL_MS);
}

function renderUsers() {
  const selectedSampleUser = els.sampleUser.value;
  const selectedVerifyUser = els.verifyUser.value;
  const options = state.users
    .map((user) => `<option value="${escapeHtml(user.username)}">${escapeHtml(user.username)}</option>`)
    .join("");
  const verifyOptions = state.users
    .map((user) => {
      const sampleCount = Number(user.sample_count || 0);
      const disabled = sampleCount <= 0 ? " disabled" : "";
      const suffix = sampleCount <= 0 ? " (enroll first)" : "";
      return `<option value="${escapeHtml(user.username)}" data-sample-count="${sampleCount}"${disabled}>${escapeHtml(user.username + suffix)}</option>`;
    })
    .join("");
  const emptyOption = '<option value="">Select user</option>';
  els.sampleUser.innerHTML = emptyOption + options;
  els.verifyUser.innerHTML = emptyOption + verifyOptions;
  restoreSelectedUser(els.sampleUser, selectedSampleUser);
  restoreSelectedUser(els.verifyUser, selectedVerifyUser);

  if (!state.users.length) {
    els.userTableBody.innerHTML = '<tr><td colspan="3">No registered users yet.</td></tr>';
    return;
  }

  els.userTableBody.innerHTML = state.users
    .map(
      (user) => `
        <tr>
          <td><strong>${escapeHtml(user.username)}</strong><br><span class="label">ID ${user.id}</span></td>
          <td>${escapeHtml(user.full_name || "Not provided")}</td>
          <td><span class="pill">${Number(user.sample_count || 0)}</span></td>
        </tr>
      `,
    )
    .join("");
}

function restoreSelectedUser(selectElement, username) {
  if (!username) return;
  const exists = state.users.some((user) => user.username === username);
  if (exists) selectElement.value = username;
  if (selectElement.selectedOptions[0]?.disabled) selectElement.value = "";
}

function selectedUserHasSamples(username) {
  const user = state.users.find((item) => item.username === username);
  return Number(user?.sample_count || 0) > 0;
}

function renderMetrics() {
  const latest = state.metrics?.latest_training_run;
  const runMetrics = latest?.metrics || latest;
  const attempts = state.metrics?.attempts || [];
  const totalSamples = state.users.reduce((sum, user) => sum + Number(user.sample_count || 0), 0);
  const alerts = attempts.filter((attempt) => attempt.decision !== "Genuine User").length;

  els.userCount.textContent = String(state.users.length);
  els.sampleTotal.textContent = `${totalSamples} collected sample${totalSamples === 1 ? "" : "s"}`;
  els.selectedModel.textContent = runMetrics?.selected_model || latest?.selected_model || "Not trained";
  els.trainingTime.textContent = latest?.created_at ? `trained ${formatDate(latest.created_at)}` : "No training run yet";
  els.accuracyValue.textContent = formatPercent(runMetrics?.accuracy);
  els.alertCount.textContent = String(alerts);
  renderModelComparison(runMetrics);

  if (!attempts.length) {
    els.attemptTableBody.innerHTML = '<tr><td colspan="5">No verification attempts yet.</td></tr>';
    return;
  }

  els.attemptTableBody.innerHTML = attempts
    .map(
      (attempt) => `
        <tr>
          <td>${formatDate(attempt.created_at)}</td>
          <td>${escapeHtml(attempt.username || String(attempt.user_id))}</td>
          <td>${decisionPill(attempt.decision)}</td>
          <td>${formatDecimal(attempt.score)}</td>
          <td>${escapeHtml(attempt.model_name || "--")}</td>
        </tr>
      `,
    )
    .join("");
}

function renderModelComparison(runMetrics) {
  const models = runMetrics?.models || {};
  const selected = runMetrics?.selected_model || "";
  const rows = Object.keys(models).map((name) => {
    const model = models[name] || {};
    const isSelected = name === selected;
    return `
      <tr class="${isSelected ? "selected-row" : ""}">
        <td><strong>${escapeHtml(name)}</strong></td>
        <td>${formatPercent(model.accuracy)}</td>
        <td>${formatPercent(model.far)}</td>
        <td>${formatPercent(model.frr)}</td>
        <td>${formatPercent(model.eer)}</td>
        <td>${isSelected ? '<span class="pill ok">Selected</span>' : '<span class="pill">Compared</span>'}</td>
      </tr>
    `;
  });

  if (!rows.length && runMetrics?.selected_model) {
    rows.push(`
      <tr class="selected-row">
        <td><strong>${escapeHtml(runMetrics.selected_model)}</strong></td>
        <td>${formatPercent(runMetrics.accuracy)}</td>
        <td>${formatPercent(runMetrics.far)}</td>
        <td>${formatPercent(runMetrics.frr)}</td>
        <td>${formatPercent(runMetrics.eer)}</td>
        <td><span class="pill ok">Fallback</span></td>
      </tr>
    `);
  }

  els.modelTableBody.innerHTML = rows.length
    ? rows.join("")
    : '<tr><td colspan="6">Train models to compare Random Forest, SVM, and MLP.</td></tr>';
}

function renderVerificationResult(result) {
  const panel = els.verificationResult;
  panel.classList.remove("genuine", "suspicious", "danger");
  const decisionClass =
    result.decision === "Genuine User" ? "genuine" : result.decision === "Suspicious User" ? "suspicious" : "danger";
  panel.classList.add(decisionClass);
  panel.querySelector("strong").textContent = result.decision;
  panel.querySelector("p").textContent = `Claimed identity: ${result.claimed_user || result.username || "--"}`;
  els.resultModel.textContent = result.model || result.model_name || "--";
  els.resultScore.textContent = formatDecimal(result.score);
  els.verifyScoreMini.textContent = formatDecimal(result.score);
  const drift = result.drift || (result.drift_alert ? "alert" : "normal");
  els.resultDrift.textContent = drift;
  els.continuousStatus.textContent = drift === "alert" ? "drift alert" : "armed";
}

function renderVerificationError(message) {
  const panel = els.verificationResult;
  panel.classList.remove("genuine", "suspicious", "danger");
  panel.classList.add("danger");
  panel.querySelector("strong").textContent = "Verification failed";
  panel.querySelector("p").textContent = message;
  els.resultModel.textContent = "--";
  els.resultScore.textContent = "--";
  els.verifyScoreMini.textContent = "--";
  els.resultDrift.textContent = "--";
  els.continuousStatus.textContent = els.continuousToggle.checked ? "armed" : "idle";
}

function drawAllCharts() {
  drawAccuracyChart();
  drawRateChart();
  drawSampleChart();
  drawFeatureChart();
}

function drawAccuracyChart() {
  const latest = state.metrics?.latest_training_run;
  const metrics = latest?.metrics || latest;
  const models = metrics?.models || {};
  const values = Object.keys(models).map((name) => ({ label: name, value: Number(models[name].accuracy || 0) }));
  if (!values.length && metrics?.selected_model) {
    values.push({ label: metrics.selected_model, value: Number(metrics.accuracy || 0) });
  }
  drawBarChart("accuracyChart", values, { max: 1, valueFormatter: formatPercent, empty: "Train models to populate accuracy." });
}

function drawRateChart() {
  const latest = state.metrics?.latest_training_run;
  const metrics = latest?.metrics || latest;
  const values = [
    { label: "FAR", value: Number(metrics?.far || 0) },
    { label: "FRR", value: Number(metrics?.frr || 0) },
    { label: "EER", value: Number(metrics?.eer || 0) },
  ];
  drawBarChart("rateChart", values, { max: 1, valueFormatter: formatPercent, accent: "#b7791f", empty: "No rates yet." });
}

function drawSampleChart() {
  const values = state.users.map((user) => ({ label: user.username, value: Number(user.sample_count || 0) }));
  const max = Math.max(3, ...values.map((item) => item.value));
  drawBarChart("sampleChart", values, { max, valueFormatter: (value) => String(Math.round(value)), empty: "Register users and collect samples." });
}

function drawFeatureChart() {
  const latest = state.metrics?.latest_training_run;
  const values = (latest?.feature_importance || [])
    .slice(0, 10)
    .map((item) => ({ label: item.feature, value: Number(item.importance || 0) }));
  const max = Math.max(0.1, ...values.map((item) => item.value));
  drawBarChart("featureChart", values, { max, valueFormatter: (value) => value.toFixed(3), accent: "#0f766e", empty: "Feature importance is available for Random Forest models." });
}

function drawBarChart(canvasId, values, options = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(320, Math.floor(rect.width || canvas.clientWidth || 640));
  const height = Number(canvas.getAttribute("height")) || 220;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  const filtered = values.filter((item) => Number.isFinite(item.value));
  if (!filtered.length) {
    ctx.fillStyle = "#62706c";
    ctx.font = "14px Segoe UI, sans-serif";
    ctx.fillText(options.empty || "No data available.", 18, 36);
    return;
  }

  const padding = { top: 18, right: 18, bottom: 42, left: 46 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const max = options.max || Math.max(...filtered.map((item) => item.value), 1);
  const barGap = 10;
  const barWidth = Math.max(18, (chartWidth - barGap * (filtered.length - 1)) / filtered.length);

  ctx.strokeStyle = "#dce4df";
  ctx.lineWidth = 1;
  for (let line = 0; line <= 4; line += 1) {
    const y = padding.top + (chartHeight / 4) * line;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
  }

  filtered.forEach((item, index) => {
    const x = padding.left + index * (barWidth + barGap);
    const barHeight = Math.max(2, (item.value / max) * chartHeight);
    const y = padding.top + chartHeight - barHeight;
    ctx.fillStyle = options.accent || (index % 2 ? "#0d4f4b" : "#0f766e");
    ctx.fillRect(x, y, barWidth, barHeight);
    ctx.fillStyle = "#14201f";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(options.valueFormatter ? options.valueFormatter(item.value) : String(item.value), x + barWidth / 2, Math.max(14, y - 5));
    ctx.save();
    ctx.translate(x + barWidth / 2, height - 12);
    ctx.rotate(filtered.length > 4 ? -0.5 : 0);
    ctx.fillStyle = "#62706c";
    ctx.fillText(truncate(item.label, 18), 0, 0);
    ctx.restore();
  });
}

async function runAction(label, action, showLoading = true) {
  try {
    if (showLoading) showNotice(`${label}...`);
    await action();
  } catch (error) {
    setApiStatus(Boolean(error.status));
    console.error(error);
    if (label.includes("Verifying")) renderVerificationError(frontendErrorMessage(error.message));
    showNotice(frontendErrorMessage(error.message), true);
  } finally {
    els.trainButton.disabled = false;
  }
}

async function apiGet(path) {
  const response = await fetch(`${API_BASE}${path}`, { headers: { Accept: "application/json" } });
  return parseResponse(response);
}

async function apiPost(path, payload) {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse(response);
}

async function parseResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    const detail = data.detail;
    const error = new Error(Array.isArray(detail) ? detail.map((item) => item.msg).join("; ") : detail || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  setApiStatus(true);
  return data;
}

function setApiStatus(isOnline) {
  els.apiStatusDot.classList.toggle("online", isOnline);
  els.apiStatusDot.classList.toggle("offline", !isOnline);
  els.apiStatusText.textContent = isOnline ? "online" : "offline";
}

function showNotice(message, isError = false) {
  els.notice.textContent = message;
  els.notice.classList.toggle("error", isError);
  els.notice.hidden = false;
  window.clearTimeout(showNotice.timer);
  showNotice.timer = window.setTimeout(() => {
    els.notice.hidden = true;
  }, isError ? 7000 : 4200);
}

function resetFormFields(formElement) {
  if (formElement && typeof formElement.reset === "function") {
    formElement.reset();
    return;
  }
  document.querySelectorAll("#registerForm input").forEach((input) => {
    input.value = "";
  });
}

function frontendErrorMessage(message) {
  const text = String(message || "");
  if (text.includes("typed phrase does not match")) {
    return "The typed phrase does not match the required phrase.";
  }
  if (text.includes("Not enough keystroke timing data")) {
    return "Not enough keystroke timing data.";
  }
  if (text.includes("User profile not found")) {
    return "User profile not found. Please enroll the user first.";
  }
  return text || "Request failed.";
}

function decisionPill(decision) {
  const normalized = String(decision || "");
  const klass = normalized === "Genuine User" ? "ok" : normalized === "Suspicious User" ? "warn" : "bad";
  return `<span class="pill ${klass}">${escapeHtml(normalized || "--")}</span>`;
}

function formatPercent(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${Math.round(number * 100)}%` : "--";
}

function formatDecimal(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "--";
}

function formatDate(value) {
  if (!value) return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

function truncate(value, length) {
  const text = String(value);
  return text.length > length ? `${text.slice(0, length - 3)}...` : text;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

window.addEventListener("resize", () => {
  window.clearTimeout(window.__chartResizeTimer);
  window.__chartResizeTimer = window.setTimeout(drawAllCharts, 120);
});
