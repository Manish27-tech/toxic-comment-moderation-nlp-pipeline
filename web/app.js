const state = { info: null };

const $ = (id) => document.getElementById(id);

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function setError(message) {
  const box = $("error");
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

function updateCount() {
  $("char-count").textContent = `${$("comment").value.length} / 2000`;
  $("scan").disabled = $("comment").value.trim().length < 3;
}

async function loadInfo() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("model info unavailable");
    state.info = await response.json();
    $("model-name").textContent = state.info.best_model.replaceAll("_", " ");
    const metrics = state.info.metrics || {};
    const entries = [
      ["accuracy", metrics.accuracy],
      ["precision", metrics.precision],
      ["recall", metrics.recall],
      ["ROC AUC", metrics.roc_auc],
    ].filter(([, value]) => typeof value === "number");
    $("metrics").innerHTML = entries
      .map(
        ([label, value]) =>
          `<div class="metric"><span>${label}</span><strong>${value.toFixed(3)}</strong></div>`
      )
      .join("");
    renderExamples(state.info.examples || []);
  } catch (error) {
    $("model-name").textContent = "model offline";
    setError(`Could not load model info: ${error.message}`);
  }
}

function renderExamples(examples) {
  const container = $("examples");
  container.innerHTML = "";
  examples.slice(0, 4).forEach((example) => {
    const button = document.createElement("button");
    button.className = "example";
    button.type = "button";
    button.innerHTML = `<b>${example.verdict}</b>${example.profile.text}`;
    button.addEventListener("click", () => {
      $("comment").value = example.profile.text;
      updateCount();
      scanComment();
    });
    container.appendChild(button);
  });
}

function renderBars(prediction) {
  const toxic = prediction.probability;
  const rows = [
    ["toxic", toxic],
    ["civil", 1 - toxic],
  ];
  $("probability-bars").innerHTML = rows
    .map(
      ([name, value], index) => `
        <div class="bar-row${index === 0 ? " top" : ""}${name === "toxic" ? " toxic" : ""}">
          <span>${name}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(value * 100, 2)}%"></div></div>
          <span class="bar-value">${value.toFixed(3)}</span>
        </div>`
    )
    .join("");
  $("threshold-copy").textContent = `P(toxic) ${toxic.toFixed(3)} · risk band ${prediction.risk_band}`;
}

function renderTokens(tokens) {
  if (!tokens.length) {
    $("tokens").innerHTML = '<span class="muted small">No token evidence for this comment.</span>';
    return;
  }
  $("tokens").innerHTML = tokens
    .map((item) => `<span class="token">${item.token} <em>${item.weight.toFixed(2)}</em></span>`)
    .join("");
}

function renderDiagnostics(values) {
  const labels = {
    comment_length: "characters",
    word_count: "words",
    caps_ratio: "caps ratio",
    exclamation_count: "exclamations",
    second_person: "second person",
    url_count: "links",
    emoji_count: "emoji",
  };
  $("diagnostics").innerHTML = Object.entries(labels)
    .filter(([key]) => key in values)
    .map(([key, label]) => {
      const value = values[key];
      const text = Number.isInteger(value) ? String(value) : Number(value).toFixed(3);
      return `<dt>${label}</dt><dd>${text}</dd>`;
    })
    .join("");
}

function renderResult(result) {
  $("result-panel").classList.remove("hidden");
  $("verdict-label").textContent = result.prediction;
  $("confidence-value").textContent = formatPercent(result.confidence);
  $("verdict-pill").textContent = result.risk_band;
  $("verdict-copy").textContent =
    result.label === 1
      ? `Toxicity probability ${formatPercent(result.probability)} puts this comment in the ${result.risk_band} band. Route it to a human moderator before any action.`
      : `Toxicity probability ${formatPercent(result.probability)} puts this comment in the ${result.risk_band} band. The wording reads as civil disagreement.`;
  renderBars(result);
  renderTokens(result.top_tokens || []);
  renderDiagnostics(result.text_stats || {});
}

async function scanComment() {
  const text = $("comment").value.trim();
  if (text.length < 3) return;
  const button = $("scan");
  button.disabled = true;
  button.firstChild.textContent = "Checking ";
  setError("");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `request failed (${response.status})`);
    }
    renderResult(await response.json());
  } catch (error) {
    setError(typeof error.message === "string" ? error.message : "Check failed");
  } finally {
    button.firstChild.textContent = "Check comment ";
    button.disabled = false;
    updateCount();
  }
}

$("comment").addEventListener("input", updateCount);
$("scan").addEventListener("click", scanComment);
$("comment").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") scanComment();
});

updateCount();
loadInfo();
