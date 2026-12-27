"use strict";

const data = JSON.parse(document.querySelector("#benchmark-data").textContent);
const provenance = data.provenance;
const libraries = [
  { id: "Smart", name: "SmartCore", color: "smart", version: "smartcore" },
  { id: "Linfa", name: "Linfa", color: "linfa", version: "linfa" },
];
const get = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
const integer = new Intl.NumberFormat("en-US");

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function time(nanoseconds) {
  if (nanoseconds >= 1e9) return number.format(nanoseconds / 1e9) + " s";
  if (nanoseconds >= 1e6) return number.format(nanoseconds / 1e6) + " ms";
  if (nanoseconds >= 1e3) return number.format(nanoseconds / 1e3) + " µs";
  return number.format(nanoseconds) + " ns";
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "" :
    new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" }).format(date);
}

function showRun() {
  const date = provenance["Generated (UTC)"] || provenance["Snapshot committed"];
  const runLabel = data.preview ?
    (provenance["Snapshot committed"] ? "Historical preview" : "Preview run") : "Run";
  const versions = libraries
    .filter((library) => provenance[library.version])
    .map((library) => library.name + " " + provenance[library.version]);
  get("run-meta").textContent = [
    date ? runLabel + " " + formatDate(date) + " (UTC)" : runLabel,
    ...versions,
    data.measurements.length + " paired comparisons",
  ].join(" · ");

  get("environment").textContent = [provenance["Model name"], provenance["Rayon threads"] ?
    provenance["Rayon threads"] + " Rayon thread" + (provenance["Rayon threads"] === "1" ? "" : "s") : null,
    provenance["Rust toolchain"]].filter(Boolean).join(" · ") || "See run provenance for available details.";
  const run = provenance["Workflow run"];
  if (run && /^https:\/\/github\.com\/cmccomb\/smartcore_vs_linfa\/actions\/runs\/\d+$/.test(run)) {
    get("workflow-link").href = run;
    get("workflow-link").hidden = false;
  }
  const commit = provenance["Source commit"] || provenance["Snapshot commit"];
  if (commit && /^[a-f0-9]{7,40}$/.test(commit)) {
    get("commit-link").href = "https://github.com/cmccomb/smartcore_vs_linfa/commit/" + commit;
    get("commit-link").hidden = false;
  }
}

function makeScale(rows) {
  const times = rows.flatMap((row) => Object.values(row.times));
  const lower = Math.floor(Math.log10(Math.min(...times.map((row) => row.lower_ns))));
  const upper = Math.max(lower + 1, Math.ceil(Math.log10(Math.max(...times.map((row) => row.upper_ns)))));
  const step = Math.ceil((upper - lower) / 5);
  const ticks = [];
  for (let power = lower; power < upper; power += step) ticks.push(10 ** power);
  ticks.push(10 ** upper);
  return {
    ticks,
    percent: (value) => (Math.log10(value) - lower) / (upper - lower) * 100,
  };
}

function chartAxis(scale) {
  const axis = element("div", "chart-grid axis");
  axis.setAttribute("aria-hidden", "true");
  const ticks = element("div", "ticks");
  scale.ticks.forEach((value, index) => {
    const end = index === 0 ? " first" : index === scale.ticks.length - 1 ? " last" : "";
    const label = element("span", "tick-label" + end, time(value));
    label.style.left = scale.percent(value) + "%";
    ticks.append(label);
  });
  axis.append(element("span", "axis-title", "Algorithm"), ticks, element("span", "axis-title", "Median fit time"));
  return axis;
}

function makeTrace(row, library, scale) {
  const track = element("span", "trace " + library.color);
  const interval = element("span", "interval");
  const point = element("span", "point");
  interval.style.left = scale.percent(row.lower_ns) + "%";
  interval.style.width = scale.percent(row.upper_ns) - scale.percent(row.lower_ns) + "%";
  point.style.left = scale.percent(row.median_ns) + "%";
  track.append(interval, point);
  return track;
}

function caseRow(row, scale) {
  const details = element("details", "case");
  const header = element("summary", "chart-grid");
  const name = element("span");
  name.append(element("span", "case-name", row.algorithm), element("span", "case-category", row.category));

  const plot = element("span", "plot");
  plot.setAttribute("aria-hidden", "true");
  for (const value of scale.ticks) {
    const line = element("span", "gridline");
    line.style.left = scale.percent(value) + "%";
    plot.append(line);
  }

  const values = element("span", "case-values");
  const expanded = element("div", "case-details");
  for (const library of libraries) {
    const measurement = row.times[library.id];
    plot.append(makeTrace(measurement, library, scale));

    const value = element("span", library.color);
    value.append(element("span", "sr-only", library.name + " "), time(measurement.median_ns));
    values.append(value);

    const detail = element("div");
    const link = element("a", "", "Criterion detail");
    link.href = measurement.url;
    link.setAttribute("aria-label", library.name + " Criterion detail for " + row.algorithm);
    detail.append(
      element("strong", "", library.name + " · " + time(measurement.median_ns)),
      element("span", "range", "95% interval " + time(measurement.lower_ns) + " to " + time(measurement.upper_ns)),
      element("span", "range", measurement.samples + " measured samples"),
      link
    );
    expanded.append(detail);
  }
  const ratio = row.times.Smart.median_ns / row.times.Linfa.median_ns;
  expanded.append(element("p", "case-ratio", "SmartCore / Linfa median time ratio " + number.format(ratio) + "×"));
  const chevron = element("span", "chevron");
  chevron.setAttribute("aria-hidden", "true");
  header.append(name, plot, values, chevron);
  details.append(header, expanded);
  return details;
}

function drawChart() {
  const size = document.querySelector('input[name="size"]:checked').value;
  const category = get("category").value;
  const chart = get("chart");
  const measuredAtSize = data.measurements.filter((row) => row.size === size);
  const visible = measuredAtSize.filter((row) => !category || row.category === category);
  const { rows, features } = data.sizes[size];
  get("dataset-description").textContent =
    integer.format(rows) + " rows × " + features + " features · " +
    visible.length + (visible.length === 1 ? " comparison" : " comparisons");

  chart.replaceChildren();
  if (visible.length) {
    const scale = makeScale(measuredAtSize);
    chart.append(chartAxis(scale), ...visible.map((row) => caseRow(row, scale)));
  } else {
    chart.append(element("p", "empty", "No timings in this run for the selected task and dataset size."));
  }
  const notes = [];
  if (!measuredAtSize.length && data.preview) {
    notes.push("This preview sampled the small and medium fixtures.");
  }
  if (size === "Large" && (!category || category === "Regression" || category === "Classification")) {
    notes.push("The support vector benchmarks run at small and medium sizes.");
  }
  if (data.preview) {
    notes.push(provenance["Snapshot committed"] ?
      "This preview uses the checked-in historical results. The methodology describes the current harness." :
      "Preview timings use a development run. See the provenance for its sampling settings.");
  }
  if (visible.length) notes.push("Open an algorithm to see its confidence intervals, sample counts, and Criterion details.");
  get("results-note").textContent = notes.join(" ");
}

function showQuality() {
  if (!data.quality.length) {
    get("quality-results").append(element("p", "empty", "No model quality results were recorded for this report."));
    return;
  }
  get("quality-link").hidden = false;
  const checks = new Map();
  for (const line of data.quality) {
    const match = /^(.+?) \(([^)]+)\): (.+)$/.exec(line);
    if (!match) continue;
    const [, name, fixture, result] = match;
    const title = name === "DBSCAN" ? "DBSCAN Clustering" : name;
    if (!checks.has(title)) checks.set(title, []);
    checks.get(title).push({ fixture, result });
  }
  for (const [name, results] of checks) {
    const card = element("article", "quality-row");
    const value = element("div");
    for (const detail of results) {
      const item = element("p");
      item.append(element("strong", "", detail.fixture[0].toUpperCase() + detail.fixture.slice(1) + " · "), detail.result);
      value.append(item);
    }
    card.append(element("h3", "", name), value);
    get("quality-results").append(card);
  }
}

document.querySelectorAll('input[name="size"]').forEach((input) => {
  input.addEventListener("change", drawChart);
});
get("category").addEventListener("change", drawChart);
showRun();
drawChart();
showQuality();
