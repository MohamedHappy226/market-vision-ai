const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const result = document.getElementById("result");
const previewImg = document.getElementById("previewImg");
const verdict = document.getElementById("verdict");
const verdictSub = document.getElementById("verdictSub");
const bars = document.getElementById("bars");
const errorBox = document.getElementById("error");
const gallery = document.getElementById("gallery");
const scoreboard = document.getElementById("scoreboard");

const pct = (n) => `${(n * 100).toFixed(1)}%`;

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.hidden = true;
}

/* ---------- prediction ---------- */

async function classify(blob, previewUrl) {
  clearError();
  dropzone.classList.add("loading");

  const body = new FormData();
  body.append("file", blob, "upload.jpg");

  try {
    const response = await fetch("/api/predict", { method: "POST", body });

    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || `Request failed (${response.status})`);
    }

    const data = await response.json();
    render(data, previewUrl);
  } catch (err) {
    showError(err.message);
    result.hidden = true;
  } finally {
    dropzone.classList.remove("loading");
  }
}

function render(data, previewUrl) {
  previewImg.src = previewUrl;

  const best = data.predictions[0];
  verdict.textContent = best.product;
  verdictSub.textContent =
    `${best.category} · ${data.product_type.name} ` +
    `(${pct(data.product_type.confidence)} confident on the type)`;

  bars.innerHTML = "";
  for (const prediction of data.predictions) {
    const li = document.createElement("li");

    const row = document.createElement("div");
    row.className = "row";

    const name = document.createElement("span");
    name.textContent = prediction.product;

    const value = document.createElement("span");
    value.className = "pct";
    value.textContent = pct(prediction.confidence);

    row.append(name, value);

    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${Math.max(prediction.confidence * 100, 1)}%`;
    track.append(fill);

    li.append(row, track);
    bars.append(li);
  }

  result.hidden = false;
  result.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- upload interactions ---------- */

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) classify(file, URL.createObjectURL(file));
});

["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  }),
);

["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  }),
);

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("That file isn't an image.");
    return;
  }
  classify(file, URL.createObjectURL(file));
});

/* ---------- samples ---------- */

async function loadSamples() {
  const response = await fetch("/api/samples");
  if (!response.ok) return;

  const samples = await response.json();

  for (const sample of samples) {
    const url = `/api/samples/${encodeURIComponent(sample.file)}`;

    const button = document.createElement("button");
    button.type = "button";
    button.title = `${sample.truth} — ${sample.category}`;

    const img = document.createElement("img");
    img.src = url;
    img.alt = sample.truth;
    img.loading = "lazy";
    button.append(img);

    button.addEventListener("click", async () => {
      const blob = await fetch(url).then((r) => r.blob());
      classify(blob, url);
    });

    gallery.append(button);
  }
}

/* ---------- metrics ---------- */

function stat(label, value) {
  const wrap = document.createElement("div");
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  wrap.append(dt, dd);
  return wrap;
}

function accuracyClass(accuracy) {
  if (accuracy >= 0.85) return "acc-good";
  if (accuracy >= 0.6) return "acc-mid";
  return "acc-bad";
}

async function loadMetrics() {
  const response = await fetch("/api/metrics");
  if (!response.ok) return;

  const metrics = await response.json();

  scoreboard.append(
    stat("Product accuracy", pct(metrics.fine_accuracy)),
    stat("Top-5 accuracy", pct(metrics.fine_top5_accuracy)),
    stat("Product type", pct(metrics.coarse_accuracy)),
    stat("Products known", String(metrics.num_fine_classes)),
  );

  const tbody = document.querySelector("#classTable tbody");
  const rows = [...metrics.per_class].sort((a, b) => b.accuracy - a.accuracy);

  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const [text, className] of [
      [row.name, ""],
      [row.coarse, ""],
      [row.category, ""],
      [String(row.total), "num"],
      [pct(row.accuracy), `num ${accuracyClass(row.accuracy)}`],
    ]) {
      const td = document.createElement("td");
      td.textContent = text;
      if (className) td.className = className;
      tr.append(td);
    }
    tbody.append(tr);
  }

  const confusions = document.getElementById("confusions");
  for (const item of metrics.top_confusions) {
    const li = document.createElement("li");
    const truth = document.createElement("strong");
    truth.textContent = item.truth;
    const predicted = document.createElement("strong");
    predicted.textContent = item.predicted;

    li.append(truth, " read as ", predicted, ` — ${item.count}×`);
    confusions.append(li);
  }
}

loadSamples();
loadMetrics();
