/*
 * Fieldwork: two buildless AI application interfaces.
 * Bundled model results and live API results are identified separately.
 * User uploads are never treated as model results without a successful response.
 */
"use strict";

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
const SHORTLIST_STORAGE_KEY = "fieldwork-dog-shortlist-v1";
const LAYOUT_STORAGE_KEY = "fieldwork-room-layout-v1";
const element = (identifier) => document.getElementById(identifier);
const dogState = { manifest: null, samples: [], query: null, uploadedFile: null, results: [], mode: "", selectedCandidate: null, shortlist: readStoredValue(SHORTLIST_STORAGE_KEY, []), inputVersion: 0 };
const floorState = { manifest: null, samples: [], plan: null, uploadedFile: null, furniture: [], selectedId: null, pixelsPerMeter: null, reference: null, markingReference: false, firstReferencePoint: null, drag: null, warnings: [], inputVersion: 0, loadVersion: 0 };
if (!Array.isArray(dogState.shortlist)) dogState.shortlist = [];
const FURNITURE_PRESETS = [
  { type: "bed", label: "Bed", widthM: 1.5, depthM: 2, color: "#bed4e8" },
  { type: "sofa", label: "Sofa", widthM: 2, depthM: .9, color: "#bad3c9" },
  { type: "table", label: "Dining table", widthM: 1.2, depthM: .75, color: "#e5d5b9" },
  { type: "desk", label: "Desk", widthM: 1.2, depthM: .6, color: "#cad1e6" },
  { type: "wardrobe", label: "Wardrobe", widthM: 1.2, depthM: .6, color: "#d3c8b9" },
  { type: "chair", label: "Chair", widthM: .5, depthM: .5, color: "#e2c7be" }
];
let toastTimer;

/* Shared helpers keep dynamic content out of HTML string interpolation. */
function readStoredValue(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function createNode(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}
function createIcon(name, className = "icon") {
  const icon = document.createElementNS(SVG_NAMESPACE, "svg");
  icon.setAttribute("class", className);
  icon.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NAMESPACE, "use");
  use.setAttribute("href", `#icon-${name}`);
  icon.appendChild(use);
  return icon;
}
function createSvgNode(tag, attributes = {}) {
  const node = document.createElementNS(SVG_NAMESPACE, tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, String(value)));
  return node;
}
function announce(message) {
  element("toast").textContent = message;
  element("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element("toast").hidden = true; }, 4200);
}
function setStatus(targetId, message, kind = "") {
  const target = element(targetId);
  target.textContent = message;
  if (target.classList.contains("status-box")) target.className = `status-box ${kind}`;
}
async function readJson(url) {
  if (window.FIELDWORK_DATA?.[url]) return structuredClone(window.FIELDWORK_DATA[url]);
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url}.`);
  return response.json();
}
function endpointFor(manifest, fallback) {
  const configured = manifest?.apiEndpoint || manifest?.api_endpoint;
  if (configured) return configured;
  const apiBase = window.FIELDWORK_CONFIG?.apiBase || "";
  return `${apiBase.replace(/\/$/, "")}${fallback}`;
}
async function postImage(endpoint, file, additionalFields = {}) {
  const formData = new FormData();
  formData.append("image", file);
  Object.entries(additionalFields).forEach(([key, value]) => formData.append(key, String(value)));
  const abortController = new AbortController();
  const requestTimeout = setTimeout(() => abortController.abort(), 120000);
  try {
    const response = await fetch(endpoint, { method: "POST", body: formData, signal: abortController.signal });
    const contentType = response.headers.get("content-type") || "";
    let payload = null;
    if (contentType.includes("json")) {
      try { payload = await response.json(); } catch { /* Status-specific guidance still applies if an error response is malformed. */ }
    }
    if (!response.ok) {
      const detail = inferenceErrorDetail(payload);
      const defaults = {
        400: "Choose a valid JPG, PNG or WebP image and try again.",
        413: "Choose an image smaller than 12 MiB and no larger than 30 million pixels.",
        422: "Choose an image file and try the request again.",
        503: "The model or its data is not ready. Complete the model setup, then try again."
      };
      if (response.status === 404) throw inferenceError("The inference endpoint was not found. Run this app with its inference server, or check the configured API address.", response.status, "unavailable");
      throw inferenceError(`Request could not complete (${response.status}). ${detail || defaults[response.status] || "Check the inference server and try again."}`, response.status);
    }
    if (!contentType.includes("json")) throw inferenceError("This address returned a page instead of model data. Run this app with its inference server, or check the configured API address.", response.status, "unavailable");
    if (!payload) throw inferenceError("The model response could not be read. Try again or check the inference server.", response.status);
    if (payload.error) throw inferenceError(inferenceErrorDetail(payload), response.status);
    return payload;
  } catch (error) {
    if (error.inferenceKind) throw error;
    if (error.name === "AbortError") throw inferenceError("The model did not finish within two minutes. Try a smaller image, or check the inference server before retrying.", 0, "timeout");
    throw inferenceError("Could not reach the inference service. Run this app with its inference server, or check the configured API address and connection.", 0, "unavailable");
  } finally { clearTimeout(requestTimeout); }
}
function inferenceError(message, status = 0, kind = "request") {
  const error = new Error(message);
  error.status = status;
  error.inferenceKind = kind;
  return error;
}
function inferenceErrorDetail(payload) {
  const detail = payload?.detail || payload?.error || payload?.message;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((entry) => typeof entry === "string" ? entry : entry.msg || entry.message || "Invalid request field.").join(" ");
  return detail?.message || "";
}
function fileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("This file could not be read."));
    reader.readAsDataURL(file);
  });
}
function imageDimensions(source) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => reject(new Error("This image could not be opened."));
    image.src = source;
  });
}
function validImageFile(file) {
  if (!file || !file.type.startsWith("image/")) { announce("Choose a JPG, PNG, WebP or another supported image file."); return false; }
  if (file.size > 12 * 1024 * 1024) { announce("Choose an image smaller than 12 MiB."); return false; }
  return true;
}
function addMetadata(container, label, value) {
  if (value === undefined || value === null || value === "") return;
  container.append(createNode("dt", "", label), createNode("dd", "", String(value)));
}
function setActiveApp(application, updateHash = true) {
  const active = application === "floor" ? "floor" : "dog";
  element("dog-app").hidden = active !== "dog";
  element("floor-app").hidden = active !== "floor";
  document.querySelectorAll(".app-tab").forEach((button) => {
    const selected = button.dataset.app === active;
    button.classList.toggle("active", selected);
    if (selected) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  });
  document.title = `${active === "dog" ? "Dog Search" : "Room Planner"} — Fieldwork`;
  if (updateHash) history.replaceState(null, "", `#${active}`);
}

/* Dog search accepts cached rankings for supplied samples and live inference for uploads. */
async function loadDogManifest() {
  try {
    dogState.manifest = await readJson("data/dogs.json");
    dogState.samples = dogState.manifest.samples || [];
    const select = element("dog-sample-select");
    select.replaceChildren();
    select.append(new Option("Choose a sample photo", ""));
    dogState.samples.forEach((sample, index) => select.append(new Option(`Sample ${String(index + 1).padStart(2, "0")}`, String(sample.id))));
    renderDogMethod();
    if (dogState.samples.length) {
      select.value = String(dogState.samples[0].id);
      selectDogSample(select.value);
      await searchDogs();
    } else {
      setStatus("dog-query-status", "No bundled sample photos are available. An uploaded photo requires the inference service.");
    }
  } catch {
    element("dog-sample-select").replaceChildren(new Option("Sample gallery not available", ""));
    setStatus("dog-query-status", "Sample data is not available yet. You can preview a photo; searching requires a connected model.");
    renderDogMethod();
  }
}
function selectDogSample(identifier) {
  const sample = dogState.samples.find((item) => String(item.id) === String(identifier));
  if (!sample) return;
  dogState.inputVersion += 1;
  dogState.query = { ...sample, image: sample.image || sample.image_url };
  dogState.uploadedFile = null;
  dogState.mode = "";
  dogState.liveModel = null;
  element("dog-file-input").value = "";
  renderQueryImage(dogState.query.image, "Sample photo");
  element("dog-search-button").disabled = false;
  element("dog-search-button").replaceChildren(document.createTextNode("View sample candidates"));
  setStatus("dog-query-status", "This sample uses a saved result from the actual model run.");
  dogState.results = [];
  renderDogResults();
  renderDogEvaluation();
}
function renderQueryImage(source, caption) {
  element("dog-query-image").src = source;
  element("dog-query-image").hidden = false;
  element("dog-query-placeholder").hidden = true;
  element("query-source-label").hidden = false;
  element("query-source-label").textContent = caption;
}
async function uploadDogImage(file) {
  if (!validImageFile(file)) return;
  const inputVersion = ++dogState.inputVersion;
  try {
    const source = await fileAsDataUrl(file);
    await imageDimensions(source);
    if (inputVersion !== dogState.inputVersion) return;
    dogState.uploadedFile = file;
    dogState.query = { id: "uploaded-reference", image: source };
    dogState.results = [];
    dogState.mode = "";
    dogState.liveModel = null;
    element("dog-sample-select").value = "";
    renderQueryImage(source, "Your uploaded photo");
    element("dog-search-button").disabled = false;
    element("dog-search-button").replaceChildren(document.createTextNode("Search uploaded photo"));
    setStatus("dog-query-status", "Photo loaded on this device. Browser CNN keeps it here; official search or server inference sends the reviewed photo to the configured service.");
    renderDogResults();
    renderDogEvaluation();
    renderDogMethod();
  } catch (error) { announce(error.message); }
}
function normalizeCandidate(candidate, index) {
  return {
    ...candidate,
    id: String(candidate.id ?? candidate.image_id ?? `candidate-${index + 1}`),
    image: candidate.image || candidate.image_url || candidate.path,
    similarity: Number(candidate.similarity ?? candidate.score),
    identity: candidate.identity ?? candidate.identity_id ?? candidate.dog_id
  };
}
async function searchDogs() {
  if (element("dog-destination")?.value && element("dog-destination").value !== "research") return searchOfficialDogs();
  if (!dogState.query) return;
  const query = dogState.query;
  const uploadedFile = dogState.uploadedFile;
  const button = element("dog-search-button");
  button.disabled = true;
  button.replaceChildren(createNode("span", "spinner"), document.createTextNode(dogState.uploadedFile ? "Searching…" : "Loading sample…"));
  try {
    let results;
    if (uploadedFile) {
      const browserMode = !element("dog-encoder-mode") || element("dog-encoder-mode").value === "browser";
      const response = browserMode ? await BrowserDog.search(element("dog-query-image"), Number(element("dog-top-k").value)) : await postImage(endpointFor(null, element("dog-encoder-mode")?.value === "improved" ? "/api/dogs/search-improved" : "/api/dogs/search"), uploadedFile, { top_k: element("dog-top-k").value });
      if (dogState.query !== query) return;
      results = response.scores || response.results || [];
      dogState.mode = browserMode ? "browser_live" : "live";
      dogState.query.identity = response.query_identity;
      if (response.model) dogState.liveModel = response.model;
      setStatus("dog-query-status", `${response.model?.name || "CNN"} inference returned ${results.length} research candidates. Similarity is not identity confidence; the dog may be absent.`, "success");
    } else {
      const storedResult = dogState.manifest?.results?.[dogState.query.id];
      results = Array.isArray(storedResult) ? storedResult : storedResult?.scores || storedResult?.results;
      if (!results) throw new Error("No saved ranking is available for this sample.");
      dogState.mode = "precomputed";
      setStatus("dog-query-status", "Showing a precomputed result from the supplied model and gallery. No new inference was run.", "success");
    }
    dogState.results = results.map(normalizeCandidate).filter((item) => item.image && Number.isFinite(item.similarity));
    renderDogResults();
    renderDogEvaluation();
    renderDogMethod();
  } catch (error) {
    if (dogState.query !== query) return;
    dogState.results = [];
    dogState.mode = error.inferenceKind === "unavailable" ? "unavailable" : "error";
    const message = uploadedFile ? `${error.message} Your photo is previewed only. Bundled samples remain available.` : error.message;
    setStatus("dog-query-status", message, "error");
    renderDogResults();
    renderDogEvaluation();
  } finally {
    if (dogState.query === query) {
      button.disabled = false;
      button.replaceChildren(document.createTextNode(dogState.uploadedFile ? "Search uploaded photo" : "View sample candidates"));
    }
  }
}
function renderDogResults() {
  const gallery = element("dog-results");
  gallery.replaceChildren();
  const modeBadge = element("dog-result-mode");
  modeBadge.className = `status-pill${dogState.results.length ? " ready" : ""}`;
  const requestFailed = dogState.mode === "unavailable" || dogState.mode === "error";
  const cutoff = Number(element("dog-cutoff")?.value || 0);
  const candidates = dogState.results.filter(candidate => candidate.source === "APMS" || candidate.similarity >= cutoff);
  const modeLabel = dogState.results.length ? (dogState.mode === "browser_live" ? "Browser CNN result" : dogState.mode === "live" ? "Live model result" : "Precomputed model result") : (dogState.mode === "unavailable" ? "Model not connected" : requestFailed ? "Request not completed" : "Ready for a reference");
  modeBadge.replaceChildren(createNode("span", "status-dot"), document.createTextNode(modeLabel));
  if (!candidates.length) {
    const empty = createNode("div", "empty-state results-empty");
    empty.append(createIcon("search", "large-icon"), createNode("h3", "", requestFailed ? "No model result to show." : "Ready when you are."), createNode("p", "", requestFailed ? "Check the request message beside your photo, then try again. Bundled samples are available for exploring real model results." : "Choose a sample or upload a reference, then find candidates."));
    gallery.append(empty);
    if (dogState.results.length) { empty.replaceChildren(createNode("h3", "", "No candidate at the selected cutoff."), createNode("p", "", "This is not proof that the dog is absent. Change the cutoff, review the crop or search a broader official date/region range. No identity is confirmed.")); modeBadge.textContent = "No candidate at cutoff"; }
    element("dog-results-caption").hidden = true;
    return;
  }
  const topK = Number(element("dog-top-k").value);
  candidates.slice(0, topK).forEach((candidate, index) => gallery.append(createCandidateCard(candidate, index)));
  element("dog-results-caption").hidden = false;
  element("dog-results-caption").textContent = `Showing ${Math.min(topK, candidates.length)} of ${candidates.length} candidates passing the selected cutoff. Scores are embedding similarity, not identity confidence. The dog may be unknown to this gallery.`;
}
function createCandidateCard(candidate, index) {
  const card = createNode("article", "candidate-card");
  const photo = createNode("div", "candidate-photo");
  const imageButton = createNode("button");
  imageButton.setAttribute("aria-label", `Compare candidate ${index + 1} with your reference`);
  const image = createNode("img");
  image.src = candidate.image;
  image.alt = `Retrieved dog candidate ${index + 1}`;
  image.loading = "lazy";
  imageButton.append(image);
  imageButton.addEventListener("click", () => compareCandidate(candidate, index));
  const saved = dogState.shortlist.some((item) => item.id === candidate.id);
  const save = createNode("button", `save-candidate${saved ? " saved" : ""}`);
  save.setAttribute("aria-label", `${saved ? "Remove" : "Save"} candidate ${index + 1} ${saved ? "from" : "to"} shortlist`);
  save.setAttribute("aria-pressed", String(saved));
  save.append(createIcon("heart"));
  save.addEventListener("click", () => toggleShortlist(candidate));
  photo.append(imageButton, createNode("span", "rank-label", String(index + 1).padStart(2, "0")), save);
  const details = createNode("div", "candidate-details");
  const nameRow = createNode("div", "candidate-name-row");
  nameRow.append(createNode("h3", "candidate-name", `Candidate ${String(index + 1).padStart(2, "0")}`), createNode("span", "candidate-score", candidate.similarity.toFixed(3)));
  const bar = createNode("div", "similarity-bar");
  bar.setAttribute("aria-hidden", "true");
  const barValue = createNode("span");
  barValue.style.width = `${Math.min(100, Math.max(0, candidate.similarity * 100))}%`;
  bar.append(barValue);
  const bottom = createNode("div", "candidate-bottom");
  const compareButton = createNode("button", "text-button", "Compare");
  compareButton.addEventListener("click", () => compareCandidate(candidate, index));
  bottom.append(createNode("span", "", "Cosine similarity"), compareButton);
  details.append(nameRow, bar, bottom);
  card.append(photo, details);
  if (typeof appendOfficialDetails === "function") appendOfficialDetails(card, candidate);
  return card;
}
function toggleShortlist(candidate) {
  const existingIndex = dogState.shortlist.findIndex((item) => item.id === candidate.id);
  if (existingIndex >= 0) dogState.shortlist.splice(existingIndex, 1);
  else dogState.shortlist.push({ id: candidate.id, image: candidate.image, similarity: candidate.similarity, source: candidate.source || "DogFaceNet research", notice_number: candidate.notice_number || null, receipt_date: candidate.receipt_date || null, place: candidate.place || null, shelter_phone: candidate.shelter_phone || null, savedAt: new Date().toISOString() });
  try { localStorage.setItem(SHORTLIST_STORAGE_KEY, JSON.stringify(dogState.shortlist)); } catch { announce("Browser storage is full. The shortlist is available for this session only."); }
  renderShortlist();
  renderDogResults();
  updateCompareSaveButton();
}
function renderShortlist() {
  element("shortlist-count").textContent = String(dogState.shortlist.length);
  element("shortlist-clear").disabled = !dogState.shortlist.length;
  const list = element("shortlist-items");
  list.replaceChildren();
  if (!dogState.shortlist.length) list.append(createNode("p", "subtle", "Save candidates with the heart button. Your shortlist stays in this browser."));
  dogState.shortlist.forEach((candidate, index) => {
    const row = createNode("div", "shortlist-item");
    const image = createNode("img");
    image.src = candidate.image;
    image.alt = `Shortlisted dog ${index + 1}`;
    const copy = createNode("div", "shortlist-item-copy");
    copy.append(createNode("strong", "", `Saved candidate ${index + 1}`), createNode("span", "", `Similarity ${Number(candidate.similarity).toFixed(3)}`));
    const remove = createNode("button", "icon-button");
    remove.setAttribute("aria-label", `Remove saved candidate ${index + 1}`);
    remove.append(createIcon("close"));
    remove.addEventListener("click", () => toggleShortlist(candidate));
    row.append(image, copy, remove);
    list.append(row);
  });
}
function compareCandidate(candidate, index) {
  dogState.selectedCandidate = candidate;
  element("compare-query").src = dogState.query.image;
  element("compare-candidate").src = candidate.image;
  element("compare-candidate-label").textContent = `Candidate ${String(index + 1).padStart(2, "0")}`;
  element("compare-score").textContent = `Cosine similarity: ${candidate.similarity.toFixed(3)}`;
  updateCompareSaveButton();
  element("compare-dialog").showModal();
}
function updateCompareSaveButton() {
  const candidate = dogState.selectedCandidate;
  if (!candidate) return;
  const saved = dogState.shortlist.some((item) => item.id === candidate.id);
  element("compare-save").replaceChildren(createIcon(saved ? "check" : "heart"), document.createTextNode(saved ? "Saved · Remove" : "Save to shortlist"));
}
function renderDogMethod() {
  const container = element("dog-method-copy");
  container.replaceChildren();
  const model = dogState.liveModel || dogState.manifest?.model;
  const metadata = createNode("dl");
  addMetadata(metadata, "Model", typeof model === "string" ? model : model?.name || "Not connected");
  addMetadata(metadata, "Revision", model?.revision);
  const dataset = dogState.manifest?.dataset;
  addMetadata(metadata, "Dataset", (typeof dataset === "string" ? dataset : dataset?.name) || dogState.manifest?.sources?.[0]?.name);
  const gallerySize = dogState.manifest?.gallery_size || dogState.manifest?.evaluation?.gallery_photo_count;
  addMetadata(metadata, "Gallery", gallerySize ? `${gallerySize} images` : undefined);
  addMetadata(metadata, "Scoring", dogState.manifest?.similarity_metric || "Cosine similarity of image embeddings");
  container.append(metadata);
  container.append(createNode("p", "", "Bundled sample rankings are saved ResNet18 outputs. Browser MobileNet runs new photographs on this device; optional Python encoders and official notices use the configured service. Shortlists stay in this browser. No score confirms identity."));
  const methodVersion = dogState.methodVersion = (dogState.methodVersion || 0) + 1;
  readJson("data/dog_model_comparison.json").then(comparison => {
    if (methodVersion !== dogState.methodVersion) return;
    const table = createNode("table", "evaluation-table");
    const head = createNode("tr"); ["Same 80-query benchmark", "Recall@1", "Recall@5"].forEach(value => head.append(createNode("th", "", value))); table.append(head);
    Object.entries(comparison.models).forEach(([name, metrics]) => { const row=createNode("tr"); row.append(createNode("td", "", name.replaceAll("_", " ")),createNode("td", "", `${metrics.correct_at_1}/80`),createNode("td", "", `${metrics.correct_at_5}/80`)); table.append(row); });
    const row=createNode("tr"); ["Browser MobileNetV1", "57/80", "72/80"].forEach(value=>row.append(createNode("td", "", value)));table.append(row);
    container.append(table,createNode("p", "", "Fixed DogFaceNet research subset. Closed-set retrieval; no current notices or independent field unknown-dog validation. The browser model has lower recall in exchange for installation-free use."));
  }).catch(() => {});
  if (dogState.manifest?.note) container.append(createNode("p", "", dogState.manifest.note));
  if (dogState.manifest?.limitations?.length) {
    const limitations = createNode("ul", "method-limitations");
    dogState.manifest.limitations.forEach((limitation) => limitations.append(createNode("li", "", limitation)));
    container.append(limitations);
  }
  const datasetUrl = dataset?.url || dogState.manifest?.dataset_url || dogState.manifest?.sources?.[0]?.url;
  if (datasetUrl && /^https?:\/\//.test(datasetUrl)) {
    const link = createNode("a", "", "Open dataset source");
    link.href = datasetUrl; link.target = "_blank"; link.rel = "noopener noreferrer";
    container.append(link);
  }
}
function renderDogEvaluation() {
  const container = element("dog-evaluation");
  container.replaceChildren();
  const identity = dogState.query?.identity ?? dogState.query?.identity_id ?? dogState.query?.dog_id;
  if (identity === undefined || identity === null) {
    container.append(createNode("p", "", "Ground-truth identity is unavailable for this reference. Similarity scores alone cannot confirm an identity."));
    return;
  }
  const shown = dogState.results.slice(0, Number(element("dog-top-k").value));
  const matches = shown.filter((candidate) => String(candidate.identity) === String(identity));
  const evaluation = dogState.manifest?.evaluation;
  if (evaluation?.metric && Number.isFinite(evaluation.value)) container.append(createNode("p", "", `Original ResNet18 benchmark: ${evaluation.metric} = ${(evaluation.value * 100).toFixed(1)}%. The table below shows the current displayed encoder results. ${evaluation.note || ""}`));
  container.append(createNode("p", "", `Reference identity label: ${identity}. ${matches.length} matching labeled image${matches.length === 1 ? "" : "s"} in the displayed top ${shown.length}. Labels are shown here for evaluation only.`));
  const table = createNode("table", "evaluation-table");
  const heading = createNode("tr");
  ["Rank", "Gallery identity", "Same label?"].forEach((text) => heading.append(createNode("th", "", text)));
  const head = createNode("thead"); head.append(heading); table.append(head);
  const body = createNode("tbody");
  shown.forEach((candidate, index) => {
    const row = createNode("tr");
    const same = candidate.identity !== undefined && String(candidate.identity) === String(identity);
    row.append(createNode("td", "", String(index + 1)), createNode("td", "", candidate.identity === undefined ? "Unavailable" : String(candidate.identity)), createNode("td", same ? "evaluation-match" : "", candidate.identity === undefined ? "—" : same ? "Yes" : "No"));
    body.append(row);
  });
  table.append(body); container.append(table);
}

/* Floor plan geometry is expressed in source-image pixels; furniture sizes are meters. */
async function loadFloorManifest() {
  try {
    floorState.manifest = await readJson("data/floorplans.json");
    floorState.samples = floorState.manifest.samples || [];
    const select = element("floor-sample-select");
    select.replaceChildren(new Option("Choose a floor plan", ""));
    floorState.samples.forEach((sample, index) => select.append(new Option(sample.name || `Sample plan ${index + 1}`, String(sample.id))));
    if (floorState.samples.length) {
      select.value = String(floorState.samples[0].id);
      await loadFloorPlan(floorState.samples[0], "precomputed");
    } else { setStatus("floor-model-status", "No bundled plan is available. Upload an image to start a manual layout."); }
  } catch {
    element("floor-sample-select").replaceChildren(new Option("Sample plans not available", ""));
    setStatus("floor-model-status", "Sample data is not available yet. Upload a plan and set a scale for manual layout editing.");
  }
  renderFurniturePalette();
  updateFloorMethod();
}
function pointPair(point) { return Array.isArray(point) ? [Number(point[0]), Number(point[1])] : [Number(point.x), Number(point.y)]; }
function featurePolygon(feature) {
  if (Array.isArray(feature)) return feature.map(pointPair);
  if (feature.polygon) return feature.polygon.map(pointPair);
  if (feature.points) return feature.points.map(pointPair);
  if ([feature.x1, feature.y1, feature.x2, feature.y2].every(Number.isFinite)) {
    const dx = feature.x2 - feature.x1;
    const dy = feature.y2 - feature.y1;
    const length = Math.hypot(dx, dy) || 1;
    const thickness = feature.thickness || 5;
    const offsetX = -dy / length * thickness / 2;
    const offsetY = dx / length * thickness / 2;
    return [[feature.x1 + offsetX, feature.y1 + offsetY], [feature.x2 + offsetX, feature.y2 + offsetY], [feature.x2 - offsetX, feature.y2 - offsetY], [feature.x1 - offsetX, feature.y1 - offsetY]];
  }
  return [];
}
function featureHoles(feature) {
  return (feature.holes || []).map((polygon) => polygon.map(pointPair)).filter((polygon) => polygon.length >= 3);
}
function featurePath(feature) {
  return [featurePolygon(feature), ...featureHoles(feature)].filter((polygon) => polygon.length >= 3).map((polygon) => `M${polygon.map((point) => point.join(",")).join("L")}Z`).join(" ");
}
function pointInFeature(point, feature) {
  const outer = featurePolygon(feature);
  return outer.length >= 3 && pointInPolygon(point, outer) && !featureHoles(feature).some((hole) => pointInPolygon(point, hole));
}
function shapeOverlapsFeature(shape, feature) {
  const outer = featurePolygon(feature);
  if (outer.length < 3) return false;
  if (shape.some((point) => pointInFeature(point, feature))) return true;
  if (outer.some((point) => pointInPolygon(point, shape))) return true;
  const boundaries = [outer, ...featureHoles(feature)];
  return boundaries.some((boundary) => shape.some((point, index) => boundary.some((other, otherIndex) => segmentsIntersect(point, shape[(index + 1) % shape.length], other, boundary[(otherIndex + 1) % boundary.length]))));
}
async function loadFloorPlan(plan, mode = "precomputed", keepFurniture = false) {
  const loadVersion = ++floorState.loadVersion;
  const imageSource = plan.image || plan.image_url;
  if (!imageSource) throw new Error("The floor plan has no image.");
  let size = plan.imageSize || plan.image_size;
  if (!size?.width || !size?.height) size = await imageDimensions(imageSource);
  if (loadVersion !== floorState.loadVersion) return;
  floorState.plan = { ...plan, image: imageSource, imageSize: size, rooms: plan.rooms || [], walls: plan.walls || [], doors: plan.doors || [], mode };
  floorState.pixelsPerMeter = Number(plan.pixelsPerMeter || plan.pixels_per_meter) || null;
  floorState.reference = plan.reference || null;
  floorState.markingReference = false;
  floorState.firstReferencePoint = null;
  floorState.drag = null;
  floorState.liveModel = null;
  floorState.selectedId = null;
  if (!keepFurniture) floorState.furniture = [];
  if (typeof resetExtraPlanner === "function") resetExtraPlanner();
  element("floor-canvas").setAttribute("viewBox", `0 0 ${size.width} ${size.height}`);
  element("floor-base-image").setAttribute("href", imageSource);
  element("floor-base-image").setAttribute("width", size.width);
  element("floor-base-image").setAttribute("height", size.height);
  element("floor-canvas-placeholder").hidden = true;
  element("floor-plan-name").textContent = plan.name || (mode === "manual" ? "Uploaded floor plan" : "Floor plan");
  element("canvas-mode-hint").hidden = true;
  element("floor-canvas-container").classList.remove("calibrating");
  const sourceDescription = mode === "manual" ? "Manual layout · no model detection has been run." : mode === "live" ? "Live model geometry · verify the detected boundaries." : "Precomputed model geometry · verify the detected boundaries.";
  setStatus("floor-model-status", sourceDescription);
  renderFloorGeometry();
  updateScaleStatus();
  updateFloorMethod();
  refreshFloor();
}
async function uploadFloorImage(file) {
  if (!validImageFile(file)) return;
  const inputVersion = ++floorState.inputVersion;
  try {
    const source = await fileAsDataUrl(file);
    const size = await imageDimensions(source);
    if (inputVersion !== floorState.inputVersion) return;
    floorState.uploadedFile = file;
    element("floor-sample-select").value = "";
    await loadFloorPlan({ id: `upload-${file.name}`, name: file.name, image: source, imageSize: size }, "manual");
    element("floor-analyze").disabled = false;
    announce("Floor plan loaded. Set a measured scale to begin, or analyze it with the connected model.");
  } catch (error) { announce(error.message); }
}
async function analyzeFloorImage() {
  if (!floorState.uploadedFile) return;
  const uploadedFile = floorState.uploadedFile;
  const originalPlan = floorState.plan;
  const button = element("floor-analyze");
  button.disabled = true;
  button.textContent = "Analyzing floor plan…";
  setStatus("floor-model-status", "Waiting for a live model result. Manual editing remains available.");
  try {
    const response = await postImage(endpointFor(floorState.manifest, "/api/floorplan/analyze"), uploadedFile);
    if (floorState.plan !== originalPlan || floorState.uploadedFile !== uploadedFile) return;
    const plan = response.plan || response;
    await loadFloorPlan({ ...plan, model: response.model || plan.model, id: originalPlan.id, name: originalPlan.name, image: plan.image || originalPlan.image, imageSize: plan.imageSize || plan.image_size || originalPlan.imageSize, pixelsPerMeter: floorState.pixelsPerMeter, reference: floorState.reference }, "live", true);
    if (response.model) floorState.liveModel = response.model;
    updateFloorMethod();
    announce("Model geometry loaded. Check the boundaries and set the scale.");
  } catch (error) {
    if (floorState.plan !== originalPlan || floorState.uploadedFile !== uploadedFile) return;
    const retainedState = originalPlan.mode === "manual" ? "Manual editing remains available; wall and door detection has not run." : "The previously loaded geometry remains in use.";
    setStatus("floor-model-status", `${error.message} ${retainedState}`);
    announce("Analysis did not finish. Check the status message; you can continue editing the layout.");
  } finally { button.disabled = !floorState.uploadedFile; button.textContent = "Analyze uploaded plan"; }
}
function renderFloorGeometry() {
  const roomLayer = element("floor-room-layer");
  const featureLayer = element("floor-feature-layer");
  roomLayer.replaceChildren(); featureLayer.replaceChildren();
  if (!floorState.plan) return;
  const colors = ["#73a99b", "#7da5c4", "#b59f79", "#b296bb", "#80aaa6"];
  floorState.plan.rooms.forEach((room, index) => {
    const polygon = featurePolygon(room);
    if (polygon.length < 3) return;
    roomLayer.append(createSvgNode("path", { d: featurePath(room), "fill-rule": "evenodd", fill: colors[index % colors.length], "fill-opacity": .12, stroke: colors[index % colors.length], "stroke-opacity": .65, "stroke-width": 1, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
  });
  floorState.plan.walls.forEach((wall) => {
    const polygon = featurePolygon(wall);
    if (polygon.length < 3) return;
    featureLayer.append(createSvgNode("path", { d: featurePath(wall), "fill-rule": "evenodd", fill: "#466c86", "fill-opacity": .14, stroke: "#547d98", "stroke-opacity": .45, "stroke-width": .7, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
  });
  floorState.plan.doors.forEach((door) => {
    const polygon = featurePolygon(door);
    if (polygon.length < 3) return;
    featureLayer.append(createSvgNode("path", { d: featurePath(door), "fill-rule": "evenodd", fill: "#e1b35e", "fill-opacity": .25, stroke: "#b28a45", "stroke-width": 1, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
  });
  const overlayVisible = element("show-room-overlay").checked;
  roomLayer.style.display = overlayVisible ? "" : "none";
  featureLayer.style.display = overlayVisible ? "" : "none";
}
function renderFurniturePalette() {
  const palette = element("furniture-palette");
  palette.replaceChildren();
  FURNITURE_PRESETS.forEach((preset) => {
    const button = createNode("button", "furniture-option");
    button.disabled = !floorState.plan || !floorState.pixelsPerMeter;
    button.append(createNode("span", "", `+ ${preset.label}`), createNode("span", "", `${preset.widthM.toFixed(2)} × ${preset.depthM.toFixed(2)} m`));
    button.addEventListener("click", () => addFurniture(preset));
    palette.append(button);
  });
}
function addFurniture(preset) {
  if (!floorState.plan || !floorState.pixelsPerMeter) return;
  const size = floorState.plan.imageSize;
  const firstRoom = floorState.plan.rooms.map(featurePolygon).find((polygon) => polygon.length >= 3);
  const roomCenter = firstRoom ? firstRoom.reduce((center, point) => [center[0] + point[0] / firstRoom.length, center[1] + point[1] / firstRoom.length], [0, 0]) : [size.width / 2, size.height / 2];
  const offset = Math.min(floorState.furniture.length * floorState.pixelsPerMeter * .12, size.width * .12);
  const item = { ...preset, id: `furniture-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`, x: Math.min(size.width, roomCenter[0] + offset), y: Math.min(size.height, roomCenter[1] + offset), rotation: 0 };
  floorState.furniture.push(item);
  floorState.selectedId = item.id;
  refreshFloor();
  focusFurniture(item.id);
}
function selectedFurniture() { return floorState.furniture.find((item) => item.id === floorState.selectedId); }
function furnitureCorners(item) {
  const halfWidth = item.widthM * floorState.pixelsPerMeter / 2;
  const halfDepth = item.depthM * floorState.pixelsPerMeter / 2;
  const radians = item.rotation * Math.PI / 180;
  const cosine = Math.cos(radians), sine = Math.sin(radians);
  return [[-halfWidth, -halfDepth], [halfWidth, -halfDepth], [halfWidth, halfDepth], [-halfWidth, halfDepth]].map(([x, y]) => [item.x + x * cosine - y * sine, item.y + x * sine + y * cosine]);
}
function pointInPolygon(point, polygon) {
  let inside = false;
  for (let i = 0, previous = polygon.length - 1; i < polygon.length; previous = i++) {
    const [x1, y1] = polygon[i], [x2, y2] = polygon[previous];
    if (((y1 > point[1]) !== (y2 > point[1])) && (point[0] < (x2 - x1) * (point[1] - y1) / (y2 - y1) + x1)) inside = !inside;
  }
  return inside;
}
function segmentsIntersect(a, b, c, d) {
  const cross = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const first = cross(a, b, c), second = cross(a, b, d), third = cross(c, d, a), fourth = cross(c, d, b);
  if (((first > 0 && second < 0) || (first < 0 && second > 0)) && ((third > 0 && fourth < 0) || (third < 0 && fourth > 0))) return true;
  const onSegment = (p, q, r) => Math.abs(cross(p, q, r)) < 1e-7 && r[0] >= Math.min(p[0], q[0]) && r[0] <= Math.max(p[0], q[0]) && r[1] >= Math.min(p[1], q[1]) && r[1] <= Math.max(p[1], q[1]);
  return onSegment(a, b, c) || onSegment(a, b, d) || onSegment(c, d, a) || onSegment(c, d, b);
}
function polygonsOverlap(first, second) {
  if (first.length < 3 || second.length < 3) return false;
  for (let i = 0; i < first.length; i++) for (let j = 0; j < second.length; j++) if (segmentsIntersect(first[i], first[(i + 1) % first.length], second[j], second[(j + 1) % second.length])) return true;
  return pointInPolygon(first[0], second) || pointInPolygon(second[0], first);
}
function computePlacementWarnings() {
  const warnings = [];
  if (!floorState.plan || !floorState.pixelsPerMeter) return warnings;
  const rooms = floorState.plan.rooms.filter((feature) => featurePolygon(feature).length >= 3);
  const walls = floorState.plan.walls.filter((feature) => featurePolygon(feature).length >= 3);
  const doors = floorState.plan.doors.filter((feature) => featurePolygon(feature).length >= 3);
  const corners = floorState.furniture.map(furnitureCorners);
  floorState.furniture.forEach((item, index) => {
    const shape = corners[index];
    if (walls.some((wall) => shapeOverlapsFeature(shape, wall))) warnings.push({ itemId: item.id, message: `${item.label} overlaps a detected wall.` });
    if (doors.some((door) => shapeOverlapsFeature(shape, door))) warnings.push({ itemId: item.id, message: `${item.label} overlaps a detected door opening.` });
    if ((floorState.plan.fixtures || []).some((fixture) => shapeOverlapsFeature(shape, fixture))) warnings.push({ itemId: item.id, message: `${item.label} overlaps a fixed fixture.` });
    if (rooms.length && !shape.every((point) => rooms.some((room) => pointInFeature(point, room)))) warnings.push({ itemId: item.id, message: `${item.label} extends outside the detected room areas.` });
    const size = floorState.plan.imageSize;
    if (shape.some(([x, y]) => x < 0 || y < 0 || x > size.width || y > size.height)) warnings.push({ itemId: item.id, message: `${item.label} extends outside the plan image.` });
    for (let otherIndex = index + 1; otherIndex < floorState.furniture.length; otherIndex++) if (polygonsOverlap(shape, corners[otherIndex])) warnings.push({ itemId: item.id, otherId: floorState.furniture[otherIndex].id, message: `${item.label} overlaps ${floorState.furniture[otherIndex].label.toLowerCase()}.` });
  });
  return warnings;
}
function drawFurniture() {
  const layer = element("floor-furniture-layer");
  const focusedIdentifier = document.activeElement?.dataset?.furnitureId;
  layer.replaceChildren();
  if (!floorState.pixelsPerMeter) return;
  const textSize = Math.max(9, Math.min(floorState.plan.imageSize.width / 80, floorState.pixelsPerMeter * .15));
  floorState.furniture.forEach((item) => {
    const width = item.widthM * floorState.pixelsPerMeter;
    const depth = item.depthM * floorState.pixelsPerMeter;
    const warning = floorState.warnings.some((entry) => entry.itemId === item.id || entry.otherId === item.id);
    const group = createSvgNode("g", { transform: `translate(${item.x} ${item.y}) rotate(${item.rotation})`, class: `furniture-item${item.id === floorState.selectedId ? " selected" : ""}${warning ? " has-warning" : ""}`, tabindex: 0, role: "button", "aria-label": `${item.label}, ${item.widthM.toFixed(2)} by ${item.depthM.toFixed(2)} meters, rotated ${item.rotation} degrees${warning ? ", placement warning" : ""}`, "data-furniture-id": item.id });
    const body = createSvgNode("rect", { x: -width / 2, y: -depth / 2, width, height: depth, rx: Math.min(5, width * .04), fill: item.color || "#bed4e8", "fill-opacity": .91, stroke: "#69899f", class: "furniture-outline" });
    group.append(body);
    if (item.type === "bed") {
      const pillowHeight = Math.min(depth * .22, floorState.pixelsPerMeter * .35);
      group.append(createSvgNode("rect", { x: -width * .38, y: -depth / 2 + depth * .07, width: width * .76, height: pillowHeight, rx: 3, fill: "#ffffff92", stroke: "#819eae", "stroke-width": .7, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
    } else if (item.type === "sofa") {
      group.append(createSvgNode("path", { d: `M${-width * .38},${-depth * .25}H${width * .38}M0,${-depth * .25}V${depth * .4}`, fill: "none", stroke: "#75918b", "stroke-width": .8, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
    } else if (item.type === "wardrobe") {
      group.append(createSvgNode("line", { x1: 0, y1: -depth / 2, x2: 0, y2: depth / 2, stroke: "#9d927f", "stroke-width": .8, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
    }
    const text = createSvgNode("text", { x: 0, y: item.type === "bed" ? depth * .1 : textSize * .15, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": textSize, "font-family": "Inter, Segoe UI, sans-serif", "font-weight": 600, fill: "#2d4b60", class: "furniture-label" });
    text.textContent = item.label;
    if (width > textSize * 4 && depth > textSize * 1.7) group.append(text);
    group.addEventListener("keydown", (event) => handleFurnitureKeyboard(event, item.id));
    group.addEventListener("focus", () => { if (floorState.selectedId !== item.id) { floorState.selectedId = item.id; refreshFloor(); } });
    layer.append(group);
  });
  if (focusedIdentifier) focusFurniture(focusedIdentifier);
}
function focusFurniture(identifier) {
  const node = [...element("floor-furniture-layer").children].find((child) => child.dataset.furnitureId === identifier);
  node?.focus({ preventScroll: true });
}
function refreshFloor(options = {}) {
  floorState.warnings = computePlacementWarnings();
  drawFurniture();
  drawReference();
  renderPlacementWarnings();
  renderLayoutList();
  renderFurniturePalette();
  if (options.updateProperties !== false) updateFurnitureProperties();
  element("floor-item-count").textContent = `${floorState.furniture.length} item${floorState.furniture.length === 1 ? "" : "s"}`;
  element("floor-save").disabled = !floorState.plan;
  element("floor-export").disabled = !floorState.plan;
  element("floor-reset").disabled = !floorState.furniture.length;
  if (typeof updateExtraPlanner === "function") updateExtraPlanner();
}
function updateFurnitureProperties() {
  const item = selectedFurniture();
  element("furniture-properties").hidden = !item;
  if (!item) return;
  element("furniture-label").value = item.label;
  element("furniture-width").value = Number(item.widthM.toFixed(2));
  element("furniture-depth").value = Number(item.depthM.toFixed(2));
}
function renderLayoutList() {
  const container = element("floor-layout-list");
  container.replaceChildren();
  if (!floorState.furniture.length) { container.append(createNode("p", "subtle", "Your furniture list will appear here.")); return; }
  floorState.furniture.forEach((item) => {
    const button = createNode("button", `layout-list-item${item.id === floorState.selectedId ? " active" : ""}`);
    const label = createNode("span");
    const dot = createNode("i", "item-color-dot"); dot.style.background = item.color;
    label.append(dot, document.createTextNode(item.label));
    button.append(label, createNode("span", "", `${item.widthM.toFixed(2)} × ${item.depthM.toFixed(2)} · ${item.rotation}°`));
    button.addEventListener("click", () => { floorState.selectedId = item.id; refreshFloor(); focusFurniture(item.id); });
    container.append(button);
  });
}
function renderPlacementWarnings() {
  const container = element("floor-warnings");
  const badge = element("checks-count");
  container.replaceChildren();
  if (!floorState.furniture.length) {
    badge.className = "status-pill"; badge.textContent = "No furniture yet";
    container.append(createNode("p", "subtle", "Add furniture to check its footprint against the available geometry.")); return;
  }
  const warnings = floorState.warnings;
  badge.className = `status-pill ${warnings.length ? "warning" : "ready"}`;
  badge.textContent = warnings.length ? `${warnings.length} check${warnings.length === 1 ? "" : "s"} to review` : "No overlaps found";
  if (!floorState.plan.walls.length && !floorState.plan.doors.length) container.append(createNode("p", "subtle", "Wall and door checks are unavailable for this plan. Furniture-to-furniture and image-boundary checks still run."));
  if (!warnings.length) {
    const success = createNode("div", "check-success");
    success.append(createIcon("check"), document.createTextNode("No overlaps in the available geometry."));
    container.append(success);
  }
  warnings.forEach((warning) => {
    const row = createNode("div", "warning-row");
    const button = createNode("button", "", warning.message);
    button.addEventListener("click", () => { floorState.selectedId = warning.itemId; refreshFloor(); focusFurniture(warning.itemId); });
    row.append(createIcon("warning"), button); container.append(row);
  });
}
function canvasPoint(event) {
  const svg = element("floor-canvas");
  const point = svg.createSVGPoint(); point.x = event.clientX; point.y = event.clientY;
  const matrix = svg.getScreenCTM();
  if (!matrix) return { x: 0, y: 0 };
  return point.matrixTransform(matrix.inverse());
}
function handleCanvasPointerDown(event) {
  if (!floorState.plan || event.button !== 0) return;
  const point = canvasPoint(event);
  if (floorState.markingReference) {
    if (!floorState.firstReferencePoint) {
      floorState.firstReferencePoint = [point.x, point.y];
      element("canvas-mode-hint").textContent = "Now click the second point of the known length.";
    } else {
      const end = [point.x, point.y];
      if (Math.hypot(end[0] - floorState.firstReferencePoint[0], end[1] - floorState.firstReferencePoint[1]) < 3) { announce("Choose two distinct points for the reference length."); return; }
      floorState.reference = { start: floorState.firstReferencePoint, end, lengthM: Number(element("reference-length").value) };
      floorState.markingReference = false; floorState.firstReferencePoint = null;
      element("canvas-mode-hint").hidden = true;
      element("floor-canvas-container").classList.remove("calibrating");
      element("floor-apply-scale").disabled = false;
      setStatus("floor-scale-status", "Reference marked. Enter its actual length and click Apply.");
      announce("Reference marked. Apply its actual length to set the scale.");
    }
    drawReference(); return;
  }
  const furnitureNode = event.target.closest("[data-furniture-id]");
  if (!furnitureNode) { floorState.selectedId = null; refreshFloor(); return; }
  const item = floorState.furniture.find((entry) => entry.id === furnitureNode.dataset.furnitureId);
  if (!item) return;
  floorState.selectedId = item.id;
  floorState.drag = { itemId: item.id, offsetX: point.x - item.x, offsetY: point.y - item.y, pointerId: event.pointerId };
  element("floor-canvas").setPointerCapture(event.pointerId);
  event.preventDefault();
  refreshFloor();
}
function handleCanvasPointerMove(event) {
  if (!floorState.drag) return;
  const item = floorState.furniture.find((entry) => entry.id === floorState.drag.itemId);
  if (!item) return;
  const point = canvasPoint(event), size = floorState.plan.imageSize;
  item.x = Math.max(0, Math.min(size.width, point.x - floorState.drag.offsetX));
  item.y = Math.max(0, Math.min(size.height, point.y - floorState.drag.offsetY));
  refreshFloor({ updateProperties: false });
}
function endFurnitureDrag(event) {
  if (!floorState.drag) return;
  if (element("floor-canvas").hasPointerCapture(event.pointerId)) element("floor-canvas").releasePointerCapture(event.pointerId);
  floorState.drag = null;
  refreshFloor();
}
function handleFurnitureKeyboard(event, identifier) {
  const item = floorState.furniture.find((entry) => entry.id === identifier);
  if (!item || !floorState.pixelsPerMeter) return;
  const amount = floorState.pixelsPerMeter * (event.shiftKey ? .25 : .05);
  const directions = { ArrowLeft: [-amount, 0], ArrowRight: [amount, 0], ArrowUp: [0, -amount], ArrowDown: [0, amount] };
  floorState.selectedId = identifier;
  if (directions[event.key]) { item.x += directions[event.key][0]; item.y += directions[event.key][1]; }
  else if (event.key.toLowerCase() === "r") item.rotation = (item.rotation + 90) % 360;
  else if (event.key === "Delete" || event.key === "Backspace") { deleteSelectedFurniture(); event.preventDefault(); return; }
  else if (event.key === "Enter" || event.key === " ") { /* Selecting from the keyboard exposes its dimension controls. */ }
  else return;
  event.preventDefault(); refreshFloor(); focusFurniture(identifier);
}
function deleteSelectedFurniture() {
  if (!floorState.selectedId) return;
  floorState.furniture = floorState.furniture.filter((item) => item.id !== floorState.selectedId);
  floorState.selectedId = null; refreshFloor();
}
function startReferenceMeasurement() {
  if (!floorState.plan) { announce("Choose or upload a floor plan first."); return; }
  floorState.markingReference = !floorState.markingReference;
  floorState.firstReferencePoint = null;
  element("canvas-mode-hint").hidden = !floorState.markingReference;
  element("canvas-mode-hint").textContent = "Click the first point of your reference length.";
  element("floor-canvas-container").classList.toggle("calibrating", floorState.markingReference);
  drawReference();
}
function applyReferenceScale() {
  const reference = floorState.reference;
  const lengthM = Number(element("reference-length").value);
  if (!reference || !Number.isFinite(lengthM) || lengthM <= 0) { announce("Mark a reference and enter a positive length in meters."); return; }
  const pixelLength = Math.hypot(reference.end[0] - reference.start[0], reference.end[1] - reference.start[1]);
  floorState.pixelsPerMeter = pixelLength / lengthM;
  reference.lengthM = lengthM; reference.applied = true;
  updateScaleStatus(); refreshFloor();
  announce("Scale applied. Furniture dimensions now use your measured reference.");
}
function updateScaleStatus() {
  const target = element("floor-scale-status");
  target.classList.toggle("ready", Boolean(floorState.pixelsPerMeter));
  target.textContent = floorState.pixelsPerMeter ? `${floorState.pixelsPerMeter.toFixed(1)} px/m · ${floorState.reference?.applied ? "your measured reference" : "provided sample scale; verify before use"}` : "A measured scale is required for furniture.";
  element("floor-apply-scale").disabled = !floorState.reference;
  element("floor-reference-button").disabled = !floorState.plan;
}
function drawReference() {
  const layer = element("floor-reference-layer"); layer.replaceChildren();
  if (!floorState.plan) return;
  const markerRadius = Math.max(3, floorState.plan.imageSize.width / 170);
  const reference = floorState.reference;
  if (floorState.firstReferencePoint) layer.append(createSvgNode("circle", { cx: floorState.firstReferencePoint[0], cy: floorState.firstReferencePoint[1], r: markerRadius, fill: "#d18b25", stroke: "#fff", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
  if (!reference) return;
  layer.append(createSvgNode("line", { x1: reference.start[0], y1: reference.start[1], x2: reference.end[0], y2: reference.end[1], stroke: "#c88a27", "stroke-width": 2, "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke", "pointer-events": "none" }));
  [reference.start, reference.end].forEach((point) => layer.append(createSvgNode("circle", { cx: point[0], cy: point[1], r: markerRadius, fill: "#c88a27", stroke: "#fff", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke", "pointer-events": "none" })));
  const text = createSvgNode("text", { x: (reference.start[0] + reference.end[0]) / 2, y: (reference.start[1] + reference.end[1]) / 2 - markerRadius * 2, "text-anchor": "middle", "font-size": markerRadius * 2.3, "font-weight": 700, fill: "#916019", stroke: "#fff", "stroke-width": 3, "paint-order": "stroke", "pointer-events": "none" });
  text.textContent = reference.applied ? `${reference.lengthM.toFixed(2)} m` : "Reference"; layer.append(text);
}
function updateFloorMethod() {
  const container = element("floor-method-copy"); container.replaceChildren();
  const model = floorState.liveModel || floorState.plan?.model || floorState.manifest?.model;
  const metadata = createNode("dl");
  addMetadata(metadata, "Model", typeof model === "string" ? model : model?.name || "Not connected");
  addMetadata(metadata, "Geometry", floorState.plan?.mode === "manual" ? "None — manual editing" : floorState.plan?.mode === "live" ? "Live model output" : floorState.plan ? "Precomputed model output" : "Not loaded");
  const dataset = floorState.manifest?.dataset;
  addMetadata(metadata, "Dataset", typeof dataset === "string" ? dataset : dataset?.name);
  if (floorState.plan) addMetadata(metadata, "Detected areas", `${floorState.plan.rooms.length} rooms · ${floorState.plan.walls.length} wall shapes · ${floorState.plan.doors.length} door shapes`);
  container.append(metadata, createNode("p", "", "Set the scale using a known measurement. The editor checks furniture footprints against the supplied wall and door geometry; model boundaries can be imperfect. These checks do not assess building regulations, structural safety or accessibility."));
  if (floorState.plan?.note || floorState.manifest?.note) container.append(createNode("p", "", floorState.plan?.note || floorState.manifest.note));
}
function makeLayoutRecord() {
  return { schemaVersion: 1, savedAt: new Date().toISOString(), coordinateSystem: "Image pixels with top-left origin; furniture widthM and depthM are meters; rotation is clockwise degrees.", plan: { ...floorState.plan, pixelsPerMeter: floorState.pixelsPerMeter, reference: floorState.reference }, furniture: floorState.furniture.map((item) => ({ ...item })), optimization: typeof plannerExtra !== "undefined" ? {result:plannerExtra.result,requests:plannerExtra.requests||[],requirements:element("planner-requirements")?.value||"",walkwayM:Number(element("walkway-width")?.value)||.5} : null };
}
function saveFloorLayout() {
  if (!floorState.plan) return;
  try { localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(makeLayoutRecord())); announce("Layout saved in this browser. Use Load saved to restore it."); }
  catch { announce("This image is too large for browser storage. Export the layout as JSON instead."); }
}
async function loadSavedLayout() {
  const record = readStoredValue(LAYOUT_STORAGE_KEY, null);
  if (!record?.plan || !Array.isArray(record.furniture)) { announce("No layout has been saved in this browser yet."); return; }
  try {
    floorState.inputVersion += 1;
    await loadFloorPlan(record.plan, record.plan.mode || "manual");
    floorState.furniture = record.furniture;
    floorState.uploadedFile = null;
    element("floor-analyze").disabled = true;
    element("floor-sample-select").value = floorState.samples.some((sample) => String(sample.id) === String(record.plan.id)) ? String(record.plan.id) : "";
    if (typeof restoreOptimizationRecord === "function") restoreOptimizationRecord(record);
    refreshFloor(); announce("Saved layout restored.");
  } catch { announce("The saved floor plan image is unavailable. Choose the original plan again."); }
}
function exportFloorLayout() {
  if (!floorState.plan) return;
  const blob = new Blob([JSON.stringify(makeLayoutRecord(), null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = "fieldwork-room-layout.json"; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  announce("Layout exported with furniture dimensions and scale.");
}

/* Event wiring is explicit so each program block has a clear application role. */
function initializeEvents() {
  document.querySelectorAll(".app-tab").forEach((button) => button.addEventListener("click", () => setActiveApp(button.dataset.app)));
  window.addEventListener("hashchange", () => setActiveApp(location.hash.slice(1), false));
  element("dog-sample-select").addEventListener("change", async (event) => { selectDogSample(event.target.value); if (event.target.value) await searchDogs(); });
  element("dog-file-input").addEventListener("change", (event) => uploadDogImage(event.target.files[0]));
  element("dog-search-button").addEventListener("click", searchDogs);
  element("dog-top-k").addEventListener("change", () => { renderDogResults(); renderDogEvaluation(); });
  const dropZone = element("dog-upload-area");
  ["dragenter", "dragover"].forEach((name) => dropZone.addEventListener(name, (event) => { event.preventDefault(); dropZone.classList.add("drag-over"); }));
  ["dragleave", "drop"].forEach((name) => dropZone.addEventListener(name, (event) => { event.preventDefault(); dropZone.classList.remove("drag-over"); }));
  dropZone.addEventListener("drop", (event) => uploadDogImage(event.dataTransfer.files[0]));
  element("shortlist-toggle").addEventListener("click", () => { element("shortlist-panel").hidden = !element("shortlist-panel").hidden; });
  element("shortlist-close").addEventListener("click", () => { element("shortlist-panel").hidden = true; });
  element("shortlist-clear").addEventListener("click", () => { dogState.shortlist = []; try { localStorage.removeItem(SHORTLIST_STORAGE_KEY); } catch { /* In-memory clearing still works if storage is unavailable. */ } renderShortlist(); renderDogResults(); updateCompareSaveButton(); });
  element("compare-close").addEventListener("click", () => element("compare-dialog").close());
  element("compare-dialog").addEventListener("click", (event) => { if (event.target === element("compare-dialog")) { const bounds = event.target.getBoundingClientRect(); if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) event.target.close(); } });
  element("compare-save").addEventListener("click", () => { if (dogState.selectedCandidate) toggleShortlist(dogState.selectedCandidate); });
  element("floor-sample-select").addEventListener("change", async (event) => {
    const sample = floorState.samples.find((plan) => String(plan.id) === event.target.value);
    if (!sample) return;
    floorState.inputVersion += 1;
    floorState.uploadedFile = null; element("floor-file-input").value = ""; element("floor-analyze").disabled = true;
    try { await loadFloorPlan(sample, "precomputed"); } catch (error) { announce(error.message); }
  });
  element("floor-file-input").addEventListener("change", (event) => uploadFloorImage(event.target.files[0]));
  element("floor-analyze").addEventListener("click", analyzeFloorImage);
  element("floor-reference-button").addEventListener("click", startReferenceMeasurement);
  element("floor-apply-scale").addEventListener("click", applyReferenceScale);
  element("show-room-overlay").addEventListener("change", renderFloorGeometry);
  element("floor-canvas").addEventListener("pointerdown", handleCanvasPointerDown);
  element("floor-canvas").addEventListener("pointermove", handleCanvasPointerMove);
  element("floor-canvas").addEventListener("pointerup", endFurnitureDrag);
  element("floor-canvas").addEventListener("pointercancel", endFurnitureDrag);
  element("furniture-label").addEventListener("input", (event) => { const item = selectedFurniture(); if (!item) return; item.label = event.target.value.trim() || FURNITURE_PRESETS.find((preset) => preset.type === item.type)?.label || "Furniture"; refreshFloor({ updateProperties: false }); });
  [["furniture-width", "widthM"], ["furniture-depth", "depthM"]].forEach(([identifier, field]) => element(identifier).addEventListener("change", (event) => { const item = selectedFurniture(); const value = Number(event.target.value); if (!item) return; if (Number.isFinite(value) && value >= .1 && value <= 20) item[field] = value; else announce("Furniture dimensions must be between 0.10 and 20 meters."); refreshFloor(); }));
  element("furniture-rotate").addEventListener("click", () => { const item = selectedFurniture(); if (item) { item.rotation = (item.rotation + 90) % 360; refreshFloor(); } });
  element("furniture-delete").addEventListener("click", deleteSelectedFurniture);
  element("floor-save").addEventListener("click", saveFloorLayout);
  element("floor-load").addEventListener("click", loadSavedLayout);
  element("floor-export").addEventListener("click", exportFloorLayout);
  element("floor-reset").addEventListener("click", () => { floorState.furniture = []; floorState.selectedId = null; refreshFloor(); announce("Furniture cleared. The floor plan and scale are unchanged."); });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") { element("shortlist-panel").hidden = true; if (floorState.markingReference) { floorState.markingReference = false; floorState.firstReferencePoint = null; element("canvas-mode-hint").hidden = true; element("floor-canvas-container").classList.remove("calibrating"); drawReference(); } } });
}

initializeEvents();
setActiveApp(location.hash.slice(1), false);
renderShortlist();
refreshFloor();
Promise.allSettled([loadDogManifest(), loadFloorManifest()]);
