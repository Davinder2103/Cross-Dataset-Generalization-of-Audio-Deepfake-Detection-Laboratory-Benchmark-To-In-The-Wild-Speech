// Demo flow: preview -> upload -> poll a request-specific job -> show saved model results.
const $ = id => document.getElementById(id);
const form = $("detect-form"), runButton = $("run"), loadButton = $("load-models");
const runLabel = id => { const r = RUNS.find(r => r.run === id); return r ? `${r.name} · ${r.condition}` : id; };
const demoUrl = id => ENDPOINTS.demoAudio.replace("__CLIP__", id.split("/").map(encodeURIComponent).join("/"));
const motion = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let busy = false, loaded = 0, previewUrl = null, current = null, marginChart = null;
const distributionCharts = new Map();
let liveSignature = "";
function setText(id, text) { if ($(id).textContent !== text) $(id).textContent = text; }

function showError(message) { $("error").textContent = message; $("error").hidden = false; }
function setBusy(value) {
  busy = value;
  runButton.disabled = value;
  loadButton.disabled = value || loaded === RUNS.length;
  ["audio", "demo", "sample-dataset", "sample-label"].forEach(id => { $(id).disabled = value; });
  form.setAttribute("aria-busy", String(value));
}
function modelStates(states) {
  const names = { waiting: "Not loaded", ready: "Loaded", loading: "Loading…", scoring: "Analysing…", complete: "Complete", failed: "Failed" };
  let count = 0;
  RUNS.forEach(r => {
    const state = states[r.run] || "waiting";
    const element = document.querySelector(`.model-state[data-run="${r.run}"]`);
    element.dataset.state = state;
    element.querySelector(".model-state-text").textContent = names[state] || state;
    if (["ready", "complete", "scoring"].includes(state)) count++;
  });
  loaded = count;
  loadButton.textContent = count === RUNS.length ? "Models loaded ✓" : "Load models";
  setText("model-summary", `${count} of ${RUNS.length} models loaded · CPU inference. Checkpoints are reused for subsequent clips.`);
}
function stages(state) {
  const keys = ["upload", "audio", "loading", "scoring", "visualizing"];
  const index = state === "done" ? keys.length : state === "references" ? 1 : keys.indexOf(state);
  document.querySelectorAll("#steps li").forEach((li, i) => {
    li.classList.toggle("complete", index >= 0 && i < index);
    li.classList.toggle("active", i === index);
  });
}
function liveRows(rows) {
  const signature = rows.map(r => `${r.run}:${r.real}`).join("|");
  if (signature === liveSignature) return;
  liveSignature = signature;
  $("live-results").replaceChildren();
  rows.forEach(r => {
    const chip = document.createElement("span"); chip.className = "live-chip";
    chip.textContent = `${runLabel(r.run)}: ${r.real ? "Real" : "Fake"}`;
    $("live-results").append(chip);
  });
}
function startProcessing(kind) {
  $("error").hidden = true;
  if (kind === "analyse") { $("result").hidden = true; current = null; }
  $("processing").hidden = false;
  $("processing-heading").replaceChildren();
  const spinner = document.createElement("span"); spinner.className = "spinner"; spinner.setAttribute("aria-hidden", "true");
  $("processing-heading").append(spinner, kind === "prepare" ? " Loading trained models" : " Analysis in progress");
  $("steps").hidden = kind === "prepare";
  $("job-progress").value = 0;
  $("elapsed").textContent = "0 s";
  $("live-results").replaceChildren();
  liveSignature = "";
  $("status").textContent = kind === "prepare" ? `Opening ${RUNS.length} saved checkpoints…` : "Sending audio to the analysis worker…";
  stages("upload");
  setBusy(true);
  $("processing").scrollIntoView({behavior: motion(), block: "nearest"});
}
function stopProcessing(message, failed = false) {
  $("processing-heading").textContent = failed ? "Analysis stopped" : message;
  if (!failed) { stages("done"); $("job-progress").value = 100; }
  setBusy(false);
}
async function responseJson(response) {
  let body;
  try { body = await response.json(); } catch (_) { throw new Error("The server returned an unreadable response. Check that the demo server is running."); }
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status}).`);
  return body;
}
async function followJob(jobId, kind) {
  let failures = 0;
  while (true) {
    let job;
    try {
      job = await responseJson(await fetch(ENDPOINTS.jobs.replace("__JOB__", jobId), {cache: "no-store"}));
      failures = 0;
    } catch (error) {
      if (++failures >= 5) throw new Error("Connection to the analysis worker was lost. The worker may still be running; check the server before retrying.");
      $("status").textContent = "Reconnecting to the analysis worker…";
      await sleep(1200); continue;
    }
    setText("status", job.message);
    $("elapsed").textContent = job.elapsed < 60 ? `${Math.round(job.elapsed)} s` : `${Math.floor(job.elapsed / 60)} min ${Math.round(job.elapsed % 60)} s`;
    $("job-progress").value = Math.max($("job-progress").value, job.progress || 0);
    modelStates(job.models);
    liveRows(job.rows || []);
    if (kind === "analyse") stages(job.state);
    if (job.state === "error") throw new Error(job.error || "The analysis could not be completed.");
    if (job.state === "done") return job.result;
    await sleep(700);
  }
}
function upload(data) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", ENDPOINTS.detect);
    xhr.responseType = "json";
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) {
        const percent = Math.round(100 * event.loaded / event.total);
        $("job-progress").value = percent;
        $("status").textContent = `Uploading audio: ${percent}% · ${(event.loaded / 1048576).toFixed(1)} / ${(event.total / 1048576).toFixed(1)} MiB`;
      } else { $("status").textContent = "Uploading audio…"; }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.job_id) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || `Audio upload failed (${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Could not reach the demo server. Check the connection and try again."));
    xhr.onabort = () => reject(new Error("The upload was interrupted."));
    xhr.send(data);
  });
}
loadButton.addEventListener("click", async () => {
  startProcessing("prepare");
  try {
    const data = await responseJson(await fetch(ENDPOINTS.prepare, {method: "POST"}));
    await followJob(data.job_id, "prepare");
    stopProcessing(`All ${RUNS.length} models loaded`);
  } catch (error) { stopProcessing("", true); showError(error.message); }
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  const file = $("audio").files[0], demo = $("demo").value;
  if (!demo && !file) return showError("Choose a dataset sample or upload an audio recording first.");
  if (file && file.size > 50 * 1048576) return showError("Choose an audio file under 50 MiB.");
  if (file && file.size === 0) return showError("The selected file is empty.");
  const data = new FormData();
  if (demo) data.append("demo", demo); else data.append("audio", file);
  startProcessing("analyse");
  try {
    const {job_id} = await upload(data);
    $("job-progress").value = 0; // Backend-stage progress begins after upload bytes reach the server.
    const result = await followJob(job_id, "analyse");
    if (result.rows.length !== RUNS.length) throw new Error("Some detectors did not return a result. Check the worker output.");
    stopProcessing("Analysis complete");
    show(result);
  } catch (error) { stopProcessing("", true); showError(error.message); }
});

function fillSamples() {
  const previous = $("demo").value;
  $("demo").replaceChildren(new Option("Choose a sample…", ""));
  DEMOS.filter(d => ($("sample-dataset").value === "all" || d.dataset === $("sample-dataset").value)
    && ($("sample-label").value === "all" || d.truth === $("sample-label").value)).forEach(d => {
    $("demo").append(new Option(`${d.truth === "bonafide" ? "Real" : "Fake"} · ${d.detail} · ${d.duration.toFixed(1)} s · ${d.file}`, d.id));
  });
  if (Array.from($("demo").options).some(o => o.value === previous)) $("demo").value = previous;
  if (previous !== $("demo").value) selectSample();
}
function clearPreviewUrl() { if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; } }
function clearPreviousResult() {
  current = null;
  $("result-player").pause();
  $("result-player").removeAttribute("src");
  $("result-player").load();
  $("result").hidden = true;
  $("processing").hidden = true;
}
function selectSample() {
  clearPreviousResult();
  const demo = DEMOS.find(d => d.id === $("demo").value);
  if (!demo) {
    if (!$("audio").files.length) { $("selected-clip").hidden = true; $("preview-player").removeAttribute("src"); $("preview-player").load(); }
    return;
  }
  clearPreviewUrl(); $("audio").value = ""; $("file-name").textContent = "No file selected";
  $("selected-title").textContent = demo.file;
  $("selected-detail").textContent = `${demo.dataset} · ${demo.truth === "bonafide" ? "Real" : "Fake"} · ${demo.detail} · ${demo.duration.toFixed(2)} s · ${demo.sample_rate.toLocaleString()} Hz`;
  $("preview-player").src = demoUrl(demo.id); $("selected-clip").hidden = false; $("error").hidden = true;
}
function selectFile() {
  clearPreviousResult();
  const file = $("audio").files[0];
  clearPreviewUrl(); $("demo").value = "";
  $("file-name").textContent = file ? file.name : "No file selected";
  $("selected-clip").hidden = !file;
  if (!file) { $("preview-player").removeAttribute("src"); $("preview-player").load(); return; }
  $("selected-title").textContent = file.name;
  $("selected-detail").textContent = `Uploaded recording · ${(file.size / 1048576).toFixed(2)} MiB · ground truth unknown`;
  previewUrl = URL.createObjectURL(file); $("preview-player").src = previewUrl;
  $("error").hidden = true;
}
$("demo").addEventListener("change", selectSample);
$("audio").addEventListener("change", selectFile);
["sample-dataset", "sample-label"].forEach(id => $(id).addEventListener("change", fillSamples));
$("drop-zone").addEventListener("dragover", event => { event.preventDefault(); if (!busy) $("drop-zone").classList.add("over"); });
$("drop-zone").addEventListener("dragleave", () => $("drop-zone").classList.remove("over"));
$("drop-zone").addEventListener("drop", event => {
  event.preventDefault(); $("drop-zone").classList.remove("over");
  if (busy) return;
  if (event.dataTransfer.files.length !== 1) return showError("Drop one audio file at a time.");
  $("audio").files = event.dataTransfer.files; selectFile();
});
$("another").addEventListener("click", () => { $("detector").scrollIntoView({behavior: motion(), block: "start"}); $("run").focus({preventScroll: true}); });
window.addEventListener("beforeunload", clearPreviewUrl);

function node(tag, text, className = "") { const element = document.createElement(tag); element.textContent = text; element.className = className; return element; }
const num = value => Number.isFinite(value) ? value.toFixed(3) : "—";
function show(result) {
  current = result;
  $("result").hidden = false; // Layout must exist before Chart.js and waveform measurements.
  $("result-player").src = $("preview-player").src;
  $("verdict").textContent = `${result.votes_real} predict Real · ${result.rows.length - result.votes_real} predict Fake`;
  $("truth-value").textContent = result.truth ? (result.truth === "bonafide" ? "Real" : "Fake") : "Unknown";
  $("truth-note").textContent = result.truth ? `${result.rows.filter(r => r.correct).length} of ${result.rows.length} match the verified dataset label.` : "Uploaded recordings have no verified label.";
  const original = result.original_sample_rate ? ` · source ${result.original_sample_rate.toLocaleString()} Hz, ${result.original_channels} channel(s)` : "";
  $("clip-info").textContent = `${result.clip ? result.clip.dataset + " · " + result.clip.file : "Uploaded recording"} · ${result.duration.toFixed(2)} s${original} · scored ${result.window.toFixed(2)} s on ${result.device}${result.repeated ? " · short audio repeated" : ""}`;
  drawCards(result); drawTable(result);
  $("dist-set").value = result.clip?.dataset === "ASVspoof 2019 eval" ? "asv_eval" : "itw";
  try { drawMargins(result); } catch (error) { showError("Scores are ready, but the decision chart could not render. The result table remains available."); console.error(error); }
  drawDistributions();
  drawWave(result.envelope);
  $("spectrogram").src = result.spectrogram;
  $("result").focus({preventScroll: true});
  $("result").scrollIntoView({behavior: motion(), block: "start"});
}
function drawCards(result) {
  $("detector-cards").replaceChildren();
  result.rows.forEach(r => {
    const card = node("article", "", "detector-card"), header = document.createElement("header");
    header.append(node("span", r.name, `family f${r.slot}`)); card.append(header, node("p", r.condition, "condition"));
    card.append(node("p", r.real ? "Real" : "Fake", `prediction prediction-${r.real ? "real" : "fake"}`));
    card.append(node("p", `Score ${num(r.score)} · threshold ${num(r.threshold)}`, "note"));
    if (result.truth) card.append(node("p", r.correct ? "✓ Matches dataset label" : "✕ Does not match dataset label", "correctness"));
    $("detector-cards").append(card);
  });
}
function drawTable(result) {
  const demo = Boolean(result.truth);
  $("result-head").replaceChildren(...["Detector", "Training", "Prediction", "Score", "Threshold", "Distance (SD)", ...(demo ? ["Saved study score", "Correct"] : [])].map(h => node("th", h)));
  $("rows").replaceChildren();
  result.rows.forEach(r => {
    const tr = document.createElement("tr");
    const values = [r.name, r.condition, r.real ? "Real" : "Fake", num(r.score), num(r.threshold), num(r.std_margin), ...(demo ? [num(r.study_score), r.correct ? "Yes" : "No"] : [])];
    values.forEach(v => tr.append(node("td", v))); $("rows").append(tr);
  });
  $("result-caption").textContent = "Score = real logit − fake logit. Thresholds were selected on ASVspoof development data. Scores are not probabilities."
    + (demo ? " Saved study scores used GPU evaluation; this demo uses CPU inference. Numeric differences are expected, especially for CSPT (GPU FP16) and LCNN (batch-sensitive features)." : "");
}
const verticalLines = {id: "verticalLines", afterDatasetsDraw(chart, _args, options) {
  const {ctx, chartArea, scales} = chart;
  for (const line of options.lines || []) {
    const x = scales.x.getPixelForValue(line.value); ctx.save(); ctx.strokeStyle = line.color; ctx.lineWidth = line.width;
    ctx.beginPath(); ctx.moveTo(x, chartArea.top); ctx.lineTo(x, chartArea.bottom); ctx.stroke();
    if (line.text) { ctx.fillStyle = css("--ink-2"); ctx.font = "11px Segoe UI, sans-serif"; ctx.textAlign = line.align || "left"; ctx.fillText(line.text, x + (line.align === "right" ? -5 : 5), chartArea.top + 12); }
    ctx.restore();
  }
}};
function drawMargins(result) {
  const labels = result.rows.map(r => runLabel(r.run));
  const span = Math.max(1, ...result.rows.map(r => Number.isFinite(r.std_margin) ? Math.abs(r.std_margin) : 0)) * 1.2;
  const options = baseOptions("Distance from threshold (SD)", "", span);
  options.scales.x.min = -span; options.parsing = true;
  options.scales.y = {type: "category", labels, offset: true, grid: {display: false}, ticks: {color: css("--ink-2"), font: {size: 11}}};
  options.interaction = {mode: "nearest", intersect: true};
  options.plugins.tooltip.callbacks = {title: items => items[0].raw.y, label: item => `${item.raw.x.toFixed(3)} SD`};
  options.plugins.verticalLines = {lines: [
    {value: 0, color: css("--ink-3"), width: 1.5},
    {value: -span, color: "transparent", width: 0, text: "← Predicted fake"},
    {value: span, color: "transparent", width: 0, text: "Predicted real →", align: "right"}
  ]};
  if (marginChart) marginChart.destroy();
  marginChart = new Chart($("margin-chart"), {type: "scatter", data: {datasets: [{data: result.rows.map(r => ({x: r.std_margin, y: runLabel(r.run)})), pointRadius: 7, pointBorderWidth: 2.5,
    pointBorderColor: result.rows.map(r => css(`--s${r.slot}`)), pointBackgroundColor: result.rows.map(r => r.aug ? "white" : css(`--s${r.slot}`))}]}, options, plugins: [verticalLines]});
}
function drawDistributions() {
  if (!current) return;
  const set = $("dist-set").value;
  current.rows.forEach(row => {
    try { drawDistribution(row, set); }
    catch (error) {
      $("reference-note-" + row.run).textContent = "This chart could not render. The detector’s score and decision are available in the result table.";
      console.error(error);
    }
  });
}
function drawDistribution(row, set) {
  const run = row.run, ref = current.reference[run];
  const note = $("reference-note-" + run), prediction = $("reference-prediction-" + run);
  prediction.textContent = `Your audio: ${row.real ? "Real" : "Fake"} · score ${num(row.score)} · threshold ${num(row.threshold)}`;
  prediction.className = `reference-prediction prediction-${row.real ? "real" : "fake"}`;
  if (distributionCharts.has(run)) { distributionCharts.get(run).destroy(); distributionCharts.delete(run); }
  if (!ref?.hist[set]) { note.textContent = "No saved distribution is available for this detector and dataset."; return; }
  const centers = ref.edges.slice(0, -1).map((e, i) => (e + ref.edges[i + 1]) / 2);
  const series = (label, counts, color, alpha, dash) => {
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    return {label, data: centers.map((x, i) => ({x, y: 100 * counts[i] / total})), stepped: "middle", borderColor: color, borderWidth: 2,
      borderDash: dash, fill: true, backgroundColor: color + alpha, pointRadius: 0};
  };
  const lo = ref.edges[0], hi = ref.edges.at(-1), clamp = v => Math.min(hi, Math.max(lo, v));
  const outside = row.score < lo || row.score > hi;
  const options = baseOptions("This detector’s score", "Clips within class (%)", hi);
  options.scales.x.min = lo;
  options.plugins.tooltip.callbacks = {title: items => `Score ≈ ${items[0].parsed.x.toFixed(2)}`, label: item => `${item.dataset.label}: ${item.parsed.y.toFixed(1)}%`};
  options.plugins.verticalLines = {lines: [
    {value: clamp(row.threshold), color: css("--ink-3"), width: 1.5},
    {value: clamp(row.score), color: css("--accent"), width: 2.5}
  ]};
  const counts = ref.hist[set];
  const sum = values => values.reduce((a, b) => a + b, 0).toLocaleString();
  note.textContent = `Reference: ${set === "itw" ? "In-the-Wild" : "ASVspoof eval"} · ${sum(counts.bonafide)} real and ${sum(counts.spoof)} fake clips.`
    + (outside ? " Your audio score is outside the displayed range; the blue marker is shown at the nearest edge." : "")
    + (row.threshold < lo || row.threshold > hi ? " The threshold is also outside this range." : "");
  distributionCharts.set(run, new Chart($("reference-chart-" + run), {type: "line", data: {datasets: [series("Real dataset clips", counts.bonafide, css("--real"), "20", []), series("Fake dataset clips", counts.spoof, css("--fake"), "18", [5, 4])]}, options, plugins: [verticalLines]}));
}
function drawWave(envelope) {
  const canvas = $("wave"), ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = 180;
  if (!width) return;
  canvas.width = Math.round(width * ratio); canvas.height = height * ratio;
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio);
  ctx.strokeStyle = css("--rule"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, 80); ctx.lineTo(width, 80); ctx.stroke();
  const peak = Math.max(1e-6, ...envelope.flat().map(Math.abs)); ctx.strokeStyle = css("--accent");
  envelope.forEach(([low, high], i) => { const x = (i / envelope.length) * width; ctx.beginPath(); ctx.moveTo(x, 80 - high / peak * 70); ctx.lineTo(x, 80 - low / peak * 70); ctx.stroke(); });
  ctx.fillStyle = css("--ink-3"); ctx.font = "11px Segoe UI, sans-serif";
  [0, 1, 2, 3, current?.window || 4.04].forEach(t => { const x = t / (current?.window || 4.04) * width; ctx.textAlign = t === 0 ? "left" : t > 4 ? "right" : "center"; ctx.fillText(t > 4 ? "4.04 s" : `${t} s`, x, 174); });
}

function initialiseReferenceLayout() {
  // An already running Flask process may still cache the preceding page template.
  // Upgrade that layout in place when the newly served script is loaded on refresh.
  if ($("reference-heading")) return;
  const selector = $("dist-set"), oldFigure = selector?.closest("figure");
  if (!oldFigure) return;
  const comparison = oldFigure.parentElement;
  comparison.classList.add("decision-comparison");
  const decisionTitle = comparison.querySelector("figcaption");
  if (decisionTitle) decisionTitle.textContent = `This audio: all ${RUNS.length} configuration decisions`;
  const decisionNote = comparison.querySelector(".note");
  if (decisionNote) decisionNote.textContent = "Left of zero: predicted fake. At or right of zero: predicted real. Filled markers: original training; hollow markers: augmented training. Distance is measured in standard deviations of held-out scores; it is not a probability or a model-accuracy measure.";
  const section = node("section", "", "reference-comparison");
  section.setAttribute("aria-labelledby", "reference-heading");
  const header = node("div", "", "section-head"), intro = document.createElement("div");
  const heading = node("h3", "Your audio compared with real and fake test clips"); heading.id = "reference-heading";
  intro.append(heading, node("p", "Each chart belongs to the named detector. The curves summarise its scores on labelled dataset recordings; the blue line marks its score for your selected audio.", "note"));
  const label = node("label", "Reference dataset", "reference-select"); label.append(selector);
  header.append(intro, label); section.append(header);
  const key = node("div", "", "reference-key"); key.setAttribute("aria-label", "Chart legend");
  [["real", "Real dataset clips"], ["fake", "Fake dataset clips"], ["clip", "Your audio score"], ["threshold", "Decision threshold"]].forEach(([kind, text]) => {
    const item = document.createElement("span"); item.append(node("i", "", `reference-line ${kind}`), text); key.append(item);
  });
  section.append(key, node("p", "Horizontal axis: this detector’s score. Vertical axis: percentage of clips within each labelled class. Each model has its own score scale; use the decision chart above to compare threshold distances.", "note reference-explanation"));
  const grid = node("div", "", "charts reference-charts");
  RUNS.forEach(r => {
    const figure = document.createElement("figure"), prediction = node("p", "", "reference-prediction");
    prediction.id = "reference-prediction-" + r.run;
    const box = node("div", "", "canvas-box"), canvas = document.createElement("canvas");
    canvas.id = "reference-chart-" + r.run; canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${runLabel(r.run)}: labelled real and fake dataset scores with your audio score and decision threshold`);
    box.append(canvas);
    const note = node("p", "", "note"); note.id = "reference-note-" + r.run;
    figure.append(node("figcaption", runLabel(r.run)), prediction, box, note); grid.append(figure);
  });
  section.append(grid, node("p", "These reference distributions come from saved test predictions. They describe dataset scores, not the uploaded audio’s frequencies. Tail scores outside the displayed percentile range are grouped into edge bins.", "note"));
  oldFigure.remove(); comparison.after(section);
}
initialiseReferenceLayout();
$("dist-set").addEventListener("change", drawDistributions);
new ResizeObserver(() => { if (current && !$("result").hidden) drawWave(current.envelope); }).observe($("wave"));
fillSamples();
fetch(ENDPOINTS.status).then(responseJson).then(s => modelStates(Object.fromEntries(RUNS.map(r => [r.run, s.loaded?.includes(r.run) ? "ready" : "waiting"]))))
  .catch(() => { $("model-summary").textContent = "Could not read model status. Check that the demo server is running."; });
