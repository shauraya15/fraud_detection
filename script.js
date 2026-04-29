const API = "http://127.0.0.1:5000/api";
let pollTimer = null;
let distChart = null;
let rocChart = null;

const WORKFLOW = ["dataset", "training", "ready", "sample", "prediction"];

const MODEL_BADGES = {
  "Logistic Regression": "LR",
  "KNN": "KNN",
  "Random Forest": "RF",
  "XGBoost": "XGB",
};

const MODEL_COLORS = {
  "Logistic Regression": "#12c2a3",
  "KNN": "#ffb84d",
  "Random Forest": "#4dd7ff",
  "XGBoost": "#89a6ff",
};

window.addEventListener("scroll", () => {
  const topbar = document.getElementById("topbar");
  if (!topbar) return;
  topbar.style.boxShadow = window.scrollY > 8 ? "0 10px 28px rgba(5, 11, 26, 0.45)" : "none";
});

function setStatus(status, label) {
  const el = document.getElementById("header-status");
  el.className = `status-chip ${status}`;
  el.querySelector(".status-label").textContent = label;
}

function setWorkflow(step) {
  const idx = WORKFLOW.indexOf(step);
  document.querySelectorAll(".step").forEach((el) => {
    const s = el.dataset.step;
    const i = WORKFLOW.indexOf(s);
    el.classList.remove("is-active", "is-done");
    if (i < idx) el.classList.add("is-done");
    if (i === idx) el.classList.add("is-active");
  });
}

function updateProgress({ progress = 0, message = "Working..." }) {
  document.getElementById("progress-fill").style.width = `${progress}%`;
  document.getElementById("progress-pct").textContent = `${progress}%`;
  document.getElementById("progress-label").textContent = message;
  if (progress >= 10 && progress < 100) setWorkflow("training");
}

async function startTraining() {
  const btn = document.getElementById("btn-train");
  btn.disabled = true;
  btn.textContent = "Training...";
  document.getElementById("training-progress-wrap").style.display = "block";
  setStatus("training", "Training");
  setWorkflow("training");
  document.getElementById("workflow").scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const res = await fetch(`${API}/train`, { method: "POST" });
    const data = await res.json();
    if (!res.ok && res.status !== 409) throw new Error(data.error || "Training start failed");
    pollTraining();
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "Start Training";
    setStatus("error", "Error");
    alert(`Could not start training: ${err.message}`);
  }
}

function pollTraining() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const res = await fetch(`${API}/status`);
      const data = await res.json();
      updateProgress(data);

      if (data.status === "ready") {
        clearInterval(pollTimer);
        onReady();
      } else if (data.status === "error") {
        clearInterval(pollTimer);
        onTrainingError(data.error || data.message || "Unknown error");
      }
    } catch (_) {
      // keep polling
    }
  }, 1200);
}

function onTrainingError(err) {
  setStatus("error", "Error");
  setWorkflow("dataset");
  const btn = document.getElementById("btn-train");
  btn.disabled = false;
  btn.textContent = "Retry Training";
  alert(`Training error:\n${err}`);
}

async function onReady() {
  setStatus("ready", "Ready");
  setWorkflow("ready");
  const btn = document.getElementById("btn-train");
  btn.disabled = false;
  btn.textContent = "Re-train";

  await Promise.all([loadDatasetStats(), loadMetrics(), loadRoc()]);
  enablePredictor();
  document.getElementById("predictor").scrollIntoView({ behavior: "smooth", block: "start" });
}

function enablePredictor() {
  document.getElementById("predictor-not-ready").style.display = "none";
  document.getElementById("predictor-form-inner").style.display = "block";
}

async function loadDatasetStats() {
  try {
    const res = await fetch(`${API}/dataset-stats`);
    if (!res.ok) return;
    const d = await res.json();

    document.getElementById("val-rows").textContent = Number(d.total_rows || 0).toLocaleString();
    document.getElementById("val-features").textContent = Number(d.total_features || 0).toLocaleString();
    document.getElementById("val-fraud").textContent = Number(d.fraud_count || 0).toLocaleString();
    document.getElementById("val-fraud-pct").textContent = `${Number(d.fraud_pct || 0).toFixed(2)}%`;

    renderClassDist(d.legit_count || 0, d.fraud_count || 0);
    setWorkflow("dataset");
  } catch (_) {}
}

function renderClassDist(legit, fraud) {
  const ctx = document.getElementById("chart-class-dist").getContext("2d");
  if (distChart) distChart.destroy();
  distChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Legitimate", "Fraud"],
      datasets: [{
        data: [legit, fraud],
        backgroundColor: ["rgba(18,194,163,0.75)", "rgba(255,94,109,0.75)"],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#c2d0ef" } },
      },
      cutout: "68%",
    },
  });
}

async function loadMetrics() {
  try {
    const res = await fetch(`${API}/metrics`);
    if (!res.ok) return;
    const data = await res.json();

    const placeholder = document.getElementById("models-placeholder");
    const grid = document.getElementById("models-grid");
    grid.innerHTML = "";

    Object.entries(data).forEach(([name, m]) => {
      const card = document.createElement("article");
      card.className = "model-card";
      card.innerHTML = `
        <div class="model-title">
          <h3>${name}</h3>
          <span class="badge">${MODEL_BADGES[name] || "ML"}</span>
        </div>
        ${renderMetricRow("Accuracy", m.accuracy)}
        ${renderMetricRow("Precision", m.precision)}
        ${renderMetricRow("Recall", m.recall)}
        ${renderMetricRow("F1", m.f1)}
        ${renderMetricRow("AUC", m.auc)}
      `;
      grid.appendChild(card);
    });

    placeholder.style.display = "none";
    grid.style.display = "grid";

    requestAnimationFrame(() => {
      grid.querySelectorAll(".fill").forEach((el) => {
        el.style.width = `${el.dataset.target}%`;
      });
    });
  } catch (_) {}
}

function renderMetricRow(label, value) {
  const v = Number(value || 0);
  return `
    <div class="metric-row">
      <div class="head"><span>${label}</span><span>${v}%</span></div>
      <div class="bar"><div class="fill" data-target="${v}"></div></div>
    </div>
  `;
}

async function loadRoc() {
  const placeholder = document.getElementById("roc-placeholder");
  const chartCard = document.getElementById("roc-chart-card");

  try {
    let roc = null;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const res = await fetch(`${API}/roc`);
      if (res.ok) {
        roc = await res.json();
        break;
      }
      if (attempt < 2) {
        await new Promise((resolve) => setTimeout(resolve, 700));
      }
    }

    if (!roc || typeof roc !== "object") {
      throw new Error("ROC payload is unavailable.");
    }

    const datasets = Object.entries(roc).map(([name, series]) => {
      const fpr = Array.isArray(series?.fpr) ? series.fpr : [];
      const tpr = Array.isArray(series?.tpr) ? series.tpr : [];
      const step = Math.max(1, Math.floor(Math.min(fpr.length, tpr.length) / 280));
      const points = [];
      for (let i = 0; i < Math.min(fpr.length, tpr.length); i += step) {
        const x = Number(fpr[i]);
        const y = Number(tpr[i]);
        if (Number.isFinite(x) && Number.isFinite(y)) {
          points.push({ x, y });
        }
      }

      return {
        label: name,
        data: points,
        borderColor: MODEL_COLORS[name] || "#89a6ff",
        borderWidth: 2,
        pointRadius: 0,
        showLine: true,
        tension: 0.25,
      };
    }).filter((d) => d.data.length > 1);

    if (datasets.length === 0) {
      throw new Error("ROC data is empty for all models.");
    }

    datasets.push({
      label: "Random",
      data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: "rgba(200,210,235,0.45)",
      borderDash: [6, 4],
      borderWidth: 1.4,
      pointRadius: 0,
      showLine: true,
    });

    placeholder.style.display = "none";
    chartCard.style.display = "block";

    const ctx = document.getElementById("chart-roc").getContext("2d");
    if (rocChart) rocChart.destroy();

    rocChart = new Chart(ctx, {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#c2d0ef" } },
        },
        scales: {
          x: {
            min: 0,
            max: 1,
            ticks: { color: "#9fb0d6" },
            grid: { color: "rgba(159,176,214,0.15)" },
            title: { display: true, text: "False Positive Rate", color: "#9fb0d6" },
          },
          y: {
            min: 0,
            max: 1,
            ticks: { color: "#9fb0d6" },
            grid: { color: "rgba(159,176,214,0.15)" },
            title: { display: true, text: "True Positive Rate", color: "#9fb0d6" },
          },
        },
      },
    });
  } catch (err) {
    if (rocChart) {
      rocChart.destroy();
      rocChart = null;
    }
    chartCard.style.display = "none";
    placeholder.style.display = "block";
    const p = placeholder.querySelector("p");
    if (p) {
      p.textContent = `ROC unavailable right now: ${err.message}`;
    }
  }
}

async function pickSample(type) {
  const status = document.getElementById("sample-status");
  setWorkflow("sample");
  setSampleButtonsLoading(true, type);
  const requestType = type === "review" ? "fraud" : type === "standard" ? "legitimate" : "random";
  status.textContent = "Selecting a real case and running prediction...";

  try {
    const res = await fetch(`${API}/predict-sample`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: requestType }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed");

    fillSampleSummary(data.transaction, data.actual_label);
    renderPrediction(data.prediction, data.models);

    const label = type === "review" ? "Review Case" : type === "standard" ? "Standard Case" : "Random Case";
    status.textContent = `${label} processed.`;
    setWorkflow("prediction");
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    setSampleButtonsLoading(false, type);
  }
}

function setSampleButtonsLoading(loading, activeType) {
  const map = {
    random: document.getElementById("btn-random"),
    review: document.getElementById("btn-review"),
    standard: document.getElementById("btn-standard"),
  };

  Object.entries(map).forEach(([type, btn]) => {
    if (!btn) return;
    btn.disabled = loading;
    if (loading && type === activeType) btn.textContent = "Loading...";
    else if (type === "random") btn.textContent = "Random Case";
    else if (type === "review") btn.textContent = "Review Case";
    else btn.textContent = "Standard Case";
  });
}

function fillSampleSummary(txn = {}, actualLabel = "Unknown") {
  document.getElementById("sample-preview").style.display = "grid";
  document.getElementById("sample-amount").textContent = `$${Number(txn.amount || 0).toFixed(2)}`;
  document.getElementById("sample-hour").textContent = String(txn.hour ?? "-");
  document.getElementById("sample-day").textContent = String(txn.day ?? "-");
  document.getElementById("sample-card").textContent = txn.card_type || "Unknown";
  document.getElementById("sample-actual").textContent = actualLabel || "Unknown";
}

function renderPrediction(prediction, models) {
  const resultCard = document.getElementById("predictor-result-card");
  const ensemble = document.getElementById("result-ensemble");
  const verdict = document.getElementById("result-verdict");
  const prob = document.getElementById("result-prob");
  const votes = document.getElementById("result-votes");
  const grid = document.getElementById("model-results-grid");

  const isFraud = Boolean(prediction?.fraud);
  ensemble.className = `result-hero ${isFraud ? "fraud" : "legit"}`;
  verdict.textContent = isFraud ? "Fraud Detected" : "Legitimate Transaction";
  prob.textContent = `Confidence: ${Number(prediction?.probability || 0).toFixed(2)}%`;
  votes.textContent = `${prediction?.votes || 0} model votes for fraud`;

  grid.innerHTML = "";
  Object.entries(models || {}).forEach(([name, r]) => {
    const article = document.createElement("article");
    article.innerHTML = `
      <p>${name}</p>
      <h4>${r.fraud ? "Fraud" : "Legitimate"}</h4>
      <span>${Number(r.probability || 0).toFixed(2)}% probability</span>
    `;
    grid.appendChild(article);
  });

  resultCard.style.display = "block";
}

(async function init() {
  setWorkflow("dataset");
  try {
    const statusRes = await fetch(`${API}/status`, { signal: AbortSignal.timeout(2000) });
    const status = await statusRes.json();

    if (status.status === "ready") {
      setStatus("ready", "Ready");
      setWorkflow("ready");
      await Promise.all([loadDatasetStats(), loadMetrics(), loadRoc()]);
      enablePredictor();
    } else if (status.status === "training") {
      setStatus("training", "Training");
      setWorkflow("training");
      document.getElementById("training-progress-wrap").style.display = "block";
      updateProgress(status);
      pollTraining();
    } else {
      setStatus("idle", "Idle");
      await loadDatasetStats();
    }
  } catch (_) {
    setStatus("idle", "Offline");
  }
})();
