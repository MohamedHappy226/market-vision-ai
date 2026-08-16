/* Market Vision — browser-side inference.
 *
 * The whole model runs here via onnxruntime-web: no API, no upload. The
 * preprocessing below has to mirror `build_transforms(train=False)` in
 * model.py exactly, or the predictions drift away from the reported accuracy.
 */

const IMAGE_SIZE = 224;
const RESIZE_TO = Math.round(IMAGE_SIZE * 1.14); // torchvision Resize(255)
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const el = {
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  result: document.getElementById("result"),
  previewImg: document.getElementById("previewImg"),
  timing: document.getElementById("timing"),
  verdict: document.getElementById("verdict"),
  verdictSub: document.getElementById("verdictSub"),
  bars: document.getElementById("bars"),
  error: document.getElementById("error"),
  gallery: document.getElementById("gallery"),
  scoreboard: document.getElementById("scoreboard"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
};

const pct = (n) => `${(n * 100).toFixed(1)}%`;

let session = null;
let classes = {};
let coarseNames = new Map();

function showError(message) {
  el.error.textContent = message;
  el.error.hidden = false;
}

function setStatus(text, state) {
  el.statusText.textContent = text;
  el.statusDot.className = `dot${state ? ` ${state}` : ""}`;
}

/* ---------- preprocessing ---------- */

/**
 * Resize the short edge to 255 and take the centre 224x224 crop, in a single
 * drawImage by mapping the crop back into source coordinates.
 */
function toTensor(image) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;

  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";

  const { width, height } = image;
  const scale = RESIZE_TO / Math.min(width, height);
  const cropInSource = IMAGE_SIZE / scale;

  ctx.drawImage(
    image,
    (width - cropInSource) / 2,
    (height - cropInSource) / 2,
    cropInSource,
    cropInSource,
    0,
    0,
    IMAGE_SIZE,
    IMAGE_SIZE,
  );

  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const pixels = IMAGE_SIZE * IMAGE_SIZE;
  const tensor = new Float32Array(3 * pixels);

  // RGBA interleaved -> planar CHW, scaled to 0..1 then normalised.
  for (let i = 0; i < pixels; i++) {
    tensor[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    tensor[pixels + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    tensor[pixels * 2 + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }

  return new ort.Tensor("float32", tensor, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/* ---------- inference ---------- */

async function classify(source, previewUrl) {
  if (!session) {
    showError("The model is still loading — give it a moment.");
    return;
  }

  el.error.hidden = true;
  el.dropzone.classList.add("loading");

  try {
    const image = await loadImage(source);
    const started = performance.now();

    const { fine_logits, coarse_logits } = await session.run({ image: toTensor(image) });

    const elapsed = performance.now() - started;

    const fineProbs = softmax(fine_logits.data);
    const coarseProbs = softmax(coarse_logits.data);

    const top = fineProbs
      .map((confidence, id) => ({ confidence, id }))
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 5);

    let bestCoarse = 0;
    for (let i = 1; i < coarseProbs.length; i++) {
      if (coarseProbs[i] > coarseProbs[bestCoarse]) bestCoarse = i;
    }

    render(
      {
        predictions: top.map(({ confidence, id }) => {
          const info = classes[String(id)];
          return {
            product: info ? info.fine : `class ${id}`,
            type: info ? info.coarse : "",
            category: info ? info.category : "",
            confidence,
          };
        }),
        productType: {
          name: coarseNames.get(bestCoarse) ?? "unknown",
          confidence: coarseProbs[bestCoarse],
        },
      },
      previewUrl,
      elapsed,
    );
  } catch (err) {
    showError(`Could not read that image — ${err.message}`);
    el.result.hidden = true;
  } finally {
    el.dropzone.classList.remove("loading");
  }
}

function loadImage(source) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("not a readable image"));
    image.src = source;
  });
}

function render(data, previewUrl, elapsed) {
  el.previewImg.src = previewUrl;
  el.timing.textContent = `Classified on your device in ${elapsed.toFixed(0)} ms`;

  const best = data.predictions[0];
  el.verdict.textContent = best.product;
  el.verdictSub.textContent =
    `${best.category} · ${data.productType.name} ` +
    `(${pct(data.productType.confidence)} confident on the type)`;

  el.bars.replaceChildren();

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
    el.bars.append(li);
  }

  el.result.hidden = false;
}

/* ---------- upload interactions ---------- */

el.dropzone.addEventListener("click", () => el.fileInput.click());

el.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el.fileInput.click();
  }
});

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files?.[0];
  if (file) classify(URL.createObjectURL(file), URL.createObjectURL(file));
});

for (const type of ["dragenter", "dragover"]) {
  el.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    el.dropzone.classList.add("dragging");
  });
}

for (const type of ["dragleave", "drop"]) {
  el.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    el.dropzone.classList.remove("dragging");
  });
}

el.dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("That file isn't an image.");
    return;
  }
  const url = URL.createObjectURL(file);
  classify(url, url);
});

/* ---------- boot ---------- */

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
  const metrics = await fetch("/assets/metrics.json").then((r) => r.json());

  el.scoreboard.append(
    stat("Product accuracy", pct(metrics.fine_accuracy)),
    stat("Top-5 accuracy", pct(metrics.fine_top5_accuracy)),
    stat("Product type", pct(metrics.coarse_accuracy)),
    stat("Products known", String(metrics.num_fine_classes)),
  );

  const tbody = document.querySelector("#classTable tbody");
  for (const row of [...metrics.per_class].sort((a, b) => b.accuracy - a.accuracy)) {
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

  for (const item of metrics.top_confusions ?? []) {
    const li = document.createElement("li");
    const truth = document.createElement("strong");
    truth.textContent = item.truth;
    const predicted = document.createElement("strong");
    predicted.textContent = item.predicted;
    li.append(truth, " read as ", predicted, ` — ${item.count}×`);
    document.getElementById("confusions").append(li);
  }
}

async function loadSamples() {
  const samples = await fetch("/assets/samples.json").then((r) => r.json());

  for (const sample of samples) {
    const url = `/assets/samples/${encodeURIComponent(sample.file)}`;

    const button = document.createElement("button");
    button.type = "button";
    button.title = `${sample.truth} — ${sample.category}`;

    const img = document.createElement("img");
    img.src = url;
    img.alt = sample.truth;
    img.loading = "lazy";
    button.append(img);

    button.addEventListener("click", () => classify(url, url));
    el.gallery.append(button);
  }
}

async function boot() {
  try {
    ort.env.wasm.wasmPaths = "/ort/";
    // Threads need cross-origin isolation headers this static host doesn't
    // send, so ask for one thread rather than let it fail over noisily.
    ort.env.wasm.numThreads = 1;

    const [loadedClasses] = await Promise.all([
      fetch("/assets/classes.json").then((r) => r.json()),
      loadMetrics(),
      loadSamples(),
    ]);

    classes = loadedClasses;
    for (const info of Object.values(classes)) {
      coarseNames.set(info.coarse_id, info.coarse);
    }

    session = await ort.InferenceSession.create("/assets/product-classifier.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    setStatus("Model ready — runs entirely in your browser", "ready");
  } catch (err) {
    setStatus("Could not load the model", "failed");
    showError(`Model failed to load: ${err.message}`);
  }
}

boot();
