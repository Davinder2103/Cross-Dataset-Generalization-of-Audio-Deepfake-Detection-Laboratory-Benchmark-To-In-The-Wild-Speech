// Line charts for ROC curves and training histories (Chart.js).
// Colour = model family (validated categorical slots 1-3); dashed = trained with augmentation.

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function baseOptions(xTitle, yTitle, xMax, yMax) {
  const ink2 = css("--ink-2"), rule = css("--rule");
  const font = { family: "Segoe UI, system-ui, sans-serif", size: 11 };
  const axis = (title, max) => ({
    type: "linear", min: 0, max, title: { display: true, text: title, color: ink2, font },
    grid: { color: rule, drawTicks: false }, border: { color: rule }, ticks: { color: ink2, font, padding: 6 },
  });
  return {
    responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
    interaction: { mode: "nearest", axis: "x", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: { titleFont: font, bodyFont: font, callbacks: { title: items => `${xTitle}: ${items[0].parsed.x}` } },
    },
    scales: { x: axis(xTitle, xMax), y: axis(yTitle, yMax) },
    elements: { point: { radius: 0, hitRadius: 8, hoverRadius: 4 }, line: { borderWidth: 2, tension: 0 } },
  };
}

function dataset(series, points) {
  const color = css(`--s${series.slot}`);
  return {
    label: `${series.name}, ${series.condition}`, data: points, borderColor: color,
    backgroundColor: color, borderDash: series.aug ? [6, 4] : [],
  };
}

function legend(elementId, series) {
  const seen = new Set();
  document.getElementById(elementId).innerHTML = series
    .filter(s => !seen.has(s.run) && seen.add(s.run))
    .map(s => `<span><i style="--c: var(--s${s.slot})" class="${s.aug ? "dashed" : ""}"></i>${s.name}, ${s.condition}</span>`)
    .join("");
}

function chartError(ids, error) {
  console.error(error);
  ids.forEach(id => {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    const message = document.createElement("p");
    message.className = "chart-error";
    message.setAttribute("role", "status");
    message.textContent = "This chart could not load. Saved measurements remain available in the tables.";
    canvas.parentElement.append(message);
  });
}

async function chartData(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Chart request failed (${response.status})`);
  return response.json();
}

async function drawRoc(url) {
  try {
  const data = await chartData(url);
  for (const [key, runs] of Object.entries(data)) {
    const sets = runs.map(r => dataset(r, r.x.map((x, i) => ({ x, y: r.y[i] }))));
    sets.push({ label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: css("--ink-3"), borderWidth: 1, pointRadius: 0 });
    const options = baseOptions("False positive rate", "True positive rate", 1, 1);
    options.plugins.tooltip.callbacks.label = item => `${item.dataset.label}: TPR ${item.parsed.y.toFixed(3)}`;
    new Chart(document.getElementById(`roc-${key}`), { type: "line", data: { datasets: sets }, options });
    legend("roc-legend", runs);
  }
  } catch (error) { chartError(["roc-asv_eval", "roc-itw"], error); }
}

async function drawHistory(url) {
  try {
  const runs = await chartData(url);
  const maxEpoch = Math.max(...runs.flatMap(r => r.epoch));
  for (const key of ["loss", "dev_eer"]) {
    const sets = runs.map(r => {
      const set = dataset(r, r.epoch.map((e, i) => ({ x: e, y: r[key][i] })));
      set.pointRadius = 2.5;
      return set;
    });
    const options = baseOptions("Epoch", key === "loss" ? "Loss" : "EER (%)", maxEpoch, undefined);
    options.scales.x.ticks.stepSize = 1;
    options.plugins.tooltip.callbacks.label = item =>
      `${item.dataset.label}: ${item.parsed.y.toFixed(key === "loss" ? 4 : 2)}${key === "loss" ? "" : " %"}`;
    new Chart(document.getElementById(key), { type: "line", data: { datasets: sets }, options });
  }
  legend("history-legend", runs);
  } catch (error) { chartError(["loss", "dev_eer"], error); }
}

function drawGap(rows) {
  try {
    const sorted = [...rows].sort((a, b) => a.itw_eer_pct - b.itw_eer_pct);
    const options = baseOptions("Equal error rate (%)", "", undefined, undefined);
    options.indexAxis = "y";
    options.scales.y = {type: "category", ticks: {color: css("--ink-2"), font: {size: 11}}, grid: {display: false}};
    options.parsing = true;
    options.plugins.legend = {display: true, labels: {color: css("--ink-2"), font: {size: 12}, boxWidth: 14}};
    options.plugins.tooltip.callbacks.label = item => `${item.dataset.label}: ${item.parsed.x.toFixed(2)}% EER`;
    new Chart(document.getElementById("gap-chart"), {type: "bar", data: {
      labels: sorted.map(r => `${r.name} · ${r.aug ? "Augmented" : "Original"}`),
      datasets: [{label: "ASVspoof eval", data: sorted.map(r => r.asv_eer_pct), backgroundColor: "#acc1e7", borderRadius: 3},
                 {label: "In-the-Wild", data: sorted.map(r => r.itw_eer_pct), backgroundColor: "#235ad6", borderRadius: 3}]
    }, options});
  } catch (error) { chartError(["gap-chart"], error); }
}
