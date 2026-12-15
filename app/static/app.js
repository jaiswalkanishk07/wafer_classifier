const $ = (id) => document.getElementById(id);

const ui = {
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  paletteSelect: $("palette-select"),
  colorNoDie: $("color-no-die"),
  colorGoodDie: $("color-good-die"),
  colorFailedDie: $("color-failed-die"),
  sampleFilter: $("sample-filter"),
  samplesGrid: $("samples-grid"),
  emptyState: $("empty-state"),
  errorBox: $("error-box"),
  resultsBody: $("results-body"),
  predClass: $("pred-class"),
  predConf: $("pred-conf"),
  shiftNote: $("shift-note"),
  inputPreview: $("input-preview"),
  npyBadge: $("npy-badge"),
  modelPreview: $("model-preview"),
  statsRow: $("stats-row"),
  probBars: $("prob-bars"),
};

let allSamples = [];
let presets = [];
let lastInput = null;
let activeObjectUrl = null;

function getPaletteParams() {
  return {
    palette_mode: ui.paletteSelect.value || "auto",
    no_die_color: ui.colorNoDie.value,
    good_die_color: ui.colorGoodDie.value,
    failed_die_color: ui.colorFailedDie.value,
  };
}

function syncSwatchesFromPreset(presetId) {
  const found = presets.find((p) => p.id === presetId);
  if (!found || !found.colors || found.colors.length !== 3) return;
  [ui.colorNoDie.value, ui.colorGoodDie.value, ui.colorFailedDie.value] = found.colors;
}

function hexToRgb(hex) {
  const s = (hex || "").replace("#", "");
  if (s.length !== 6) return null;
  return [
    parseInt(s.slice(0, 2), 16),
    parseInt(s.slice(2, 4), 16),
    parseInt(s.slice(4, 6), 16),
  ];
}

function relLuminance([r, g, b]) {
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

function darkenForContrast([r, g, b], targetLum = 0.36) {
  const lum = relLuminance([r, g, b]);
  if (lum <= targetLum || lum === 0) return [r, g, b];
  const scale = targetLum / lum;
  return [Math.round(r * scale), Math.round(g * scale), Math.round(b * scale)];
}

function applyReactiveTheme(data) {
  const root = document.documentElement.style;
  const colors = data?.source?.colors;
  if (!colors || colors.length !== 3) {
    root.setProperty("--accent", "#b10010");
    root.setProperty("--accent-dim", "rgba(177, 0, 16, 0.09)");
    root.setProperty("--bg", "#f8f5ef");
    return;
  }

  const goodRgb = hexToRgb(colors[1]);
  const failRgb = hexToRgb(colors[2]);
  let chosen = failRgb;
  if (!chosen || relLuminance(chosen) > 0.62) {
    chosen = goodRgb || [177, 0, 16];
  }
  const [ar, ag, ab] = darkenForContrast(chosen);

  const tintSrc = goodRgb && relLuminance(goodRgb) < 0.88 ? goodRgb : [ar, ag, ab];
  const br = Math.round(248 * 0.6 + tintSrc[0] * 0.4);
  const bg = Math.round(245 * 0.6 + tintSrc[1] * 0.4);
  const bb = Math.round(239 * 0.6 + tintSrc[2] * 0.4);

  root.setProperty("--accent", `rgb(${ar}, ${ag}, ${ab})`);
  root.setProperty("--accent-dim", `rgba(${ar}, ${ag}, ${ab}, 0.09)`);
  root.setProperty("--bg", `rgb(${br}, ${bg}, ${bb})`);
}

function showError(message) {
  ui.errorBox.textContent = message;
  ui.errorBox.hidden = false;
  ui.emptyState.hidden = true;
}

function clearActiveSample() {
  const prev = ui.samplesGrid.querySelector('button[data-active="true"]');
  if (prev) prev.removeAttribute("data-active");
}

function makeStatChip(label, value) {
  const li = document.createElement("li");
  li.append(document.createTextNode(`${label}: `));
  const strong = document.createElement("strong");
  strong.textContent = value;
  li.append(strong);
  return li;
}

function renderResult(data, inputUrl, isNpy = false) {
  ui.errorBox.hidden = true;
  applyReactiveTheme(data);
  ui.emptyState.hidden = true;

  // Retrigger smooth reveal transition on new prediction
  ui.resultsBody.hidden = true;
  void ui.resultsBody.offsetWidth;
  ui.resultsBody.hidden = false;

  ui.predClass.textContent = data.predicted_class;
  ui.predClass.dataset.none = String(data.predicted_class === "none");
  ui.predConf.textContent = `${(data.confidence * 100).toFixed(1)}%`;

  if (data.shift_applied) {
    ui.shiftNote.textContent =
      `Calibration note: raw softmax preferred "${data.raw_predicted_class}" ` +
      `(${(data.raw_confidence * 100).toFixed(1)}%), adjusted to "${data.predicted_class}" ` +
      `by none_shift = ${data.none_shift}.`;
    ui.shiftNote.hidden = false;
  } else {
    ui.shiftNote.hidden = true;
  }

  ui.inputPreview.hidden = isNpy;
  ui.npyBadge.hidden = !isNpy;
  if (!isNpy) ui.inputPreview.src = inputUrl;
  ui.modelPreview.src = data.preview_image;

  const stats = data.die_stats;
  const statsFrag = document.createDocumentFragment();
  statsFrag.append(
    makeStatChip("Dies", String(stats.total_dies)),
    makeStatChip("Failed", `${stats.failed_dies} (${(stats.fail_rate * 100).toFixed(1)}%)`),
    makeStatChip("Input", data.source.style)
  );
  if (data.source.colour_error !== null) {
    statsFrag.append(makeStatChip("Colour err", String(data.source.colour_error)));
  }
  ui.statsRow.replaceChildren(statsFrag);

  const barsFrag = document.createDocumentFragment();
  const fillNodes = [];
  data.probabilities.forEach((item) => {
    const pct = (item.probability * 100).toFixed(1);
    const row = document.createElement("div");
    if (item.class_name === data.predicted_class) row.dataset.top = "true";

    const nameSpan = document.createElement("span");
    nameSpan.textContent = item.class_name;

    const track = document.createElement("div");
    const fill = document.createElement("span");
    fill.style.width = "0%";
    fillNodes.push([fill, `${pct}%`]);
    track.append(fill);

    const pctSpan = document.createElement("span");
    pctSpan.textContent = `${pct}%`;

    row.append(nameSpan, track, pctSpan);
    barsFrag.append(row);
  });
  ui.probBars.replaceChildren(barsFrag);

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      fillNodes.forEach(([fill, targetWidth]) => {
        fill.style.width = targetWidth;
      });
    });
  });
}

async function uploadFile(file) {
  lastInput = { type: "file", file };
  clearActiveSample();

  const form = new FormData();
  form.append("file", file);
  Object.entries(getPaletteParams()).forEach(([k, v]) => form.append(k, v));

  const isNpy = file.name.toLowerCase().endsWith(".npy");
  if (activeObjectUrl) {
    URL.revokeObjectURL(activeObjectUrl);
    activeObjectUrl = null;
  }
  const localUrl = isNpy ? "" : (activeObjectUrl = URL.createObjectURL(file));

  ui.dropzone.dataset.scanning = "true";
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "Prediction failed.");
      return;
    }
    renderResult(data, localUrl, isNpy);
  } catch (err) {
    showError(`Network error: ${err.message}`);
  } finally {
    delete ui.dropzone.dataset.scanning;
  }
}

async function runSample(sample, buttonEl) {
  lastInput = { type: "sample", sample, buttonEl };
  clearActiveSample();
  buttonEl.dataset.active = "true";

  const qs = new URLSearchParams(getPaletteParams()).toString();
  ui.dropzone.dataset.scanning = "true";
  try {
    const res = await fetch(
      `/api/predict-sample/${encodeURIComponent(sample.filename)}?${qs}`,
      { method: "POST" }
    );
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "Sample prediction failed.");
      return;
    }
    renderResult(data, sample.url, false);
  } catch (err) {
    showError(`Network error: ${err.message}`);
  } finally {
    delete ui.dropzone.dataset.scanning;
  }
}

function rerunLastInput() {
  if (!lastInput) return;
  if (lastInput.type === "file") uploadFile(lastInput.file);
  else if (lastInput.type === "sample") runSample(lastInput.sample, lastInput.buttonEl);
}

function renderSamples() {
  const onePerClass = ui.sampleFilter.value === "one-per-class";
  const seen = new Set();
  const visible = onePerClass
    ? allSamples.filter((s) => (seen.has(s.label) ? false : (seen.add(s.label), true)))
    : allSamples;

  const frag = document.createDocumentFragment();
  visible.forEach((sample, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.index = String(allSamples.indexOf(sample));

    const img = document.createElement("img");
    img.src = sample.url;
    img.alt = sample.filename;
    img.loading = "lazy";

    const label = document.createElement("span");
    label.textContent = sample.filename.replace(".png", "");

    btn.append(img, label);
    frag.append(btn);
  });
  ui.samplesGrid.replaceChildren(frag);
}

async function loadPalettes() {
  try {
    const res = await fetch("/api/palettes");
    const data = await res.json();
    presets = data.palettes || [];

    const customOpt = ui.paletteSelect.querySelector('option[value="custom"]');
    const frag = document.createDocumentFragment();
    presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      frag.append(opt);
    });
    ui.paletteSelect.insertBefore(frag, customOpt);
    if (presets.length > 0) syncSwatchesFromPreset(presets[0].id);
  } catch (_err) {
    // Fallback HTML options remain usable
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    allSamples = data.samples || [];
    renderSamples();
  } catch (_err) {
    const msg = document.createElement("p");
    msg.textContent = "Could not load sample list.";
    ui.samplesGrid.replaceChildren(msg);
  }
}

// Single delegated listener for all sample buttons
ui.samplesGrid.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-index]");
  if (!btn) return;
  const sample = allSamples[Number(btn.dataset.index)];
  if (sample) runSample(sample, btn);
});

ui.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  ui.dropzone.dataset.drag = "true";
});

ui.dropzone.addEventListener("dragleave", () => {
  delete ui.dropzone.dataset.drag;
});

ui.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  delete ui.dropzone.dataset.drag;
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});

ui.fileInput.addEventListener("change", () => {
  const file = ui.fileInput.files[0];
  if (file) uploadFile(file);
  ui.fileInput.value = "";
});

ui.paletteSelect.addEventListener("change", () => {
  if (ui.paletteSelect.value.startsWith("preset:")) {
    syncSwatchesFromPreset(ui.paletteSelect.value);
  }
  rerunLastInput();
});

[ui.colorNoDie, ui.colorGoodDie, ui.colorFailedDie].forEach((picker) => {
  picker.addEventListener("change", () => {
    ui.paletteSelect.value = "custom";
    rerunLastInput();
  });
});

ui.sampleFilter.addEventListener("change", renderSamples);

loadPalettes();
loadSamples();
