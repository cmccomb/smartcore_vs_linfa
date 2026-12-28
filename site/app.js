"use strict";

const data = JSON.parse(document.querySelector("#benchmark-data").textContent);
const provenance = data.provenance;
const libraries = [
  { id: "Smart", name: "SmartCore", color: "smart", version: "smartcore" },
  { id: "Linfa", name: "Linfa", color: "linfa", version: "linfa" },
];
const filters = document.querySelector("#filters");
const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
const intervalNumber = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 5 });
const integer = new Intl.NumberFormat("en-US");

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function time(nanoseconds, formatter = number) {
  if (nanoseconds >= 1e9) return formatter.format(nanoseconds / 1e9) + " s";
  if (nanoseconds >= 1e6) return formatter.format(nanoseconds / 1e6) + " ms";
  if (nanoseconds >= 1e3) return formatter.format(nanoseconds / 1e3) + " µs";
  return formatter.format(nanoseconds) + " ns";
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "" :
    new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" }).format(date);
}

function showRun() {
  const date = provenance["Generated (UTC)"] || provenance["Snapshot committed"];
  const runLabel = data.preview ? "Preview run" : "Run";
  const versions = libraries
    .filter((library) => provenance[library.version])
    .map((library) => library.name + " " + provenance[library.version]);
  byId("run-line").textContent = [
    date ? runLabel + " " + formatDate(date) + " (UTC)" : runLabel,
    ...versions,
    data.measurements.length + " paired comparisons",
  ].join(" · ");

  const fields = [
    ["Generated", date ? formatDate(date) + " (UTC)" : "Not recorded"],
    ["CPU", provenance["Model name"]],
    ["Operating system", provenance["Operating system"]],
    ["Rust toolchain", provenance["Rust toolchain"]],
    ["Rayon threads", provenance["Rayon threads"]],
    ["Sampling", provenance["Criterion sampling"]],
    ["Pass order", provenance["Pass order"]],
    ["Source revision", provenance["Source commit"] || provenance["Snapshot commit"]],
  ].filter(([, value]) => value);
  const environment = byId("environment");
  for (const [name, value] of fields) {
    environment.append(element("dt", "", name), element("dd", "", value));
  }

  const run = provenance["Workflow run"];
  if (run && /^https:\/\/github\.com\/cmccomb\/smartcore_vs_linfa\/actions\/runs\/\d+$/.test(run)) {
    byId("workflow-link").href = run;
    byId("workflow-link").hidden = false;
  }
  const commit = provenance["Source commit"] || provenance["Snapshot commit"];
  if (commit && /^[a-f0-9]{7,40}$/.test(commit)) {
    byId("commit-link").href = "https://github.com/cmccomb/smartcore_vs_linfa/commit/" + commit;
    byId("commit-link").hidden = false;
  }
}

function boxValues(box) {
  return [box.lower, box.q1, box.median, box.q3, box.upper, ...box.outliers];
}

function makeScale(rows) {
  const samples = rows.flatMap((row) =>
    Object.values(row.times).flatMap(({ box }) => boxValues(box))
  );
  const lower = Math.floor(Math.log10(Math.min(...samples)));
  const upper = Math.max(lower + 1, Math.ceil(Math.log10(Math.max(...samples))));
  const step = Math.ceil((upper - lower) / 5);
  const ticks = [];
  for (let power = lower; power < upper; power += step) ticks.push(10 ** power);
  ticks.push(10 ** upper);
  return {
    ticks,
    percent: (value) => (Math.log10(value) - lower) / (upper - lower) * 100,
  };
}

function chartAxis(scale, format = time, nameLabel = "Algorithm", valueLabel = "Median time") {
  const axis = element("div", "chart-grid axis");
  axis.setAttribute("aria-hidden", "true");
  const ticks = element("div", "plot-axis");
  scale.ticks.forEach((value, index) => {
    const end = index === 0 ? " first" : index === scale.ticks.length - 1 ? " last" : "";
    const label = element("span", "tick-label" + end, format(value));
    label.style.left = scale.percent(value) + "%";
    ticks.append(label);
  });
  axis.append(element("span", "", nameLabel), ticks, element("span", "", valueLabel), element("span"));
  return axis;
}

function makePlot(scale, parity) {
  const plot = element("span", "plot");
  plot.setAttribute("aria-hidden", "true");
  for (const value of scale.ticks) {
    const line = element("span", value === parity ? "gridline parity" : "gridline");
    line.style.left = scale.percent(value) + "%";
    plot.append(line);
  }
  return plot;
}

function plotMark(className, value, scale, end = value) {
  const mark = element("span", className);
  const left = scale.percent(value);
  mark.style.left = left + "%";
  if (end !== value) mark.style.width = scale.percent(end) - left + "%";
  return mark;
}

function makeBox(box, style, scale) {
  const track = element("span", "trace " + style);
  track.append(
    plotMark("whisker", box.lower, scale, box.upper),
    plotMark("quartiles", box.q1, scale, box.q3),
    plotMark("median", box.median, scale),
    ...box.outliers.map((outlier) => plotMark("outlier", outlier, scale))
  );
  return track;
}

function samplePlot(box, library) {
  const values = boxValues(box);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const scale = { percent: (value) => min === max ? 50 : (value - min) / (max - min) * 100 };
  const plot = element("span", "plot sample-plot");
  plot.setAttribute("aria-hidden", "true");
  plot.append(makeBox(box, library.color, scale));
  const limits = element("span", "sample-limits");
  limits.append(element("span", "", time(min)), element("span", "", time(max)));
  const figure = element("div", "sample-distribution");
  figure.append(plot, limits);
  return figure;
}

function caseRow(row, scale) {
  const details = element("details", "case");
  const header = element("summary", "chart-grid");
  const name = element("span");
  name.append(element("span", "case-name", row.algorithm), element("span", "case-category", row.category));
  const plot = makePlot(scale);
  const values = element("span", "case-values");
  const expanded = element("div", "case-details");

  for (const library of libraries) {
    const measurement = row.times[library.id];
    plot.append(makeBox(measurement.box, library.color, scale));
    const value = element("span", library.color);
    value.append(element("span", "sr-only", library.name + " "), time(measurement.median_ns));
    values.append(value);

    const detail = element("div");
    detail.append(
      element("strong", "", library.name + " · " + time(measurement.median_ns)),
      samplePlot(measurement.box, library),
      element("span", "range", "Middle 50% " + time(measurement.box.q1) + " to " + time(measurement.box.q3))
    );
    const passes = element("div", "pass-list");
    for (const pass of measurement.passes) {
      passes.append(element("p", "range",
        pass.name + " · " + time(pass.median_ns) + " · 95% median interval " +
        time(pass.lower_ns, intervalNumber) + " to " + time(pass.upper_ns, intervalNumber) +
        " · " + pass.samples + " samples"
      ));
    }
    detail.append(passes);
    expanded.append(detail);
  }

  const ratio = element("p", "case-ratio", "SmartCore ÷ Linfa median-time ratio " + formatRatio(row.ratio));
  if (row.pass_ratios.length > 1) {
    ratio.append(element("span", "range", row.pass_ratios
      .map((pass) => pass.name + " " + formatRatio(pass.ratio)).join(" · ")));
    const ratios = row.pass_ratios.map((pass) => pass.ratio);
    if (Math.min(...ratios) < 1 && Math.max(...ratios) > 1) {
      ratio.append(element("span", "range", "The faster library differed between passes."));
    }
  }
  expanded.append(ratio);
  const chevron = element("span", "chevron");
  chevron.setAttribute("aria-hidden", "true");
  header.append(name, plot, values, chevron);
  details.append(header, expanded);
  return details;
}

const formatRatio = (value) => number.format(value) + "×";

function describeSize(size) {
  const { rows, features } = data.sizes[size];
  return integer.format(rows) + " rows × " + features + " features";
}

function poolRow(pool, scale, bySize) {
  const details = element("details", "case");
  const header = element("summary", "chart-grid");
  const name = element("span");
  const count = pool.algorithms.length;
  const coverage = bySize ? describeSize(pool.name) : pool.pairs + (pool.pairs === 1 ? " pair" : " pairs");
  name.append(element("span", "case-name", pool.name), element("span", "case-category",
    count + (count === 1 ? " algorithm" : " algorithms") + " · " + coverage));
  const plot = makePlot(scale, 1);
  plot.append(plotMark("pooled-point", pool.ratio, scale));
  const value = element("span", "pooled-value", formatRatio(pool.ratio));
  value.prepend(element("span", "sr-only", "SmartCore divided by Linfa "));
  const chevron = element("span", "chevron");
  chevron.setAttribute("aria-hidden", "true");
  header.append(name, plot, value, chevron);

  const components = element("ul", "pooled-components");
  for (const algorithm of pool.algorithms) {
    const item = element("li");
    const label = element("span", "", algorithm.name);
    if (!bySize) label.append(element("span", "range", algorithm.sizes.join(", ")));
    item.append(label, element("strong", "", formatRatio(algorithm.ratio)));
    components.append(item);
  }
  details.append(header, components);
  return details;
}

function previewNote() {
  return data.preview ? "This is a shortened development run; use the full saved run for publication." : "";
}

function selectedPools(category, bySize) {
  return bySize ? (data.size_pools[category] || []) :
    data.pools.filter((pool) => !category || pool.name === category);
}

function drawPools(category) {
  const chart = byId("chart");
  const bySize = filters.elements.group.value === "size";
  const pools = selectedPools(category, bySize);
  const measured = data.measurements.filter((row) => !category || row.category === category);
  const sizeCount = new Set(measured.map((row) => row.size)).size;
  byId("case-description").textContent = measured.length + " measured pairs across " +
    sizeCount + (sizeCount === 1 ? " dataset size" : " dataset sizes");
  chart.setAttribute("aria-label", "Pooled SmartCore to Linfa timing ratios");

  if (!pools.length) {
    chart.append(element("p", "empty", "No timings are available for this selection."));
  } else {
    const allPools = [...data.pools, ...Object.values(data.size_pools).flat()];
    const extent = Math.max(1, Math.ceil(Math.max(...allPools.map((pool) => Math.abs(Math.log10(pool.ratio))))));
    const scale = {
      ticks: [10 ** -extent, 1, 10 ** extent],
      percent: (value) => (Math.log10(value) / extent + 1) * 50,
    };
    chart.append(chartAxis(scale, formatRatio, bySize ? "Dataset size" : "Category", "SmartCore ÷ Linfa"),
      ...pools.map((pool) => poolRow(pool, scale, bySize)));
  }
  const coverageVaries = bySize && new Set(pools.map((pool) =>
    pool.algorithms.map(({ name }) => name).join(",")
  )).size > 1;
  byId("results-note").textContent = [
    bySize ? "Each measured algorithm contributes one ratio per size." :
      "Each algorithm contributes one ratio averaged across its measured sizes.",
    coverageVaries ? "Coverage varies by size; expand a row to inspect it." : "",
    previewNote(),
  ].filter(Boolean).join(" ");
}

function drawChart() {
  const size = filters.elements.size.value;
  const category = filters.elements.category.value;
  const chart = byId("chart");
  const pooled = size === "Pooled";
  byId("pool-controls").hidden = !pooled;
  byId("timing-legend").hidden = pooled;
  byId("timing-heading").textContent = pooled ? "Pooled timing ratios" : "Benchmark times";
  byId("timing-description").textContent = pooled ?
    "Geometric means summarize the selected measured cases." :
    "Box plots show the spread of per-iteration timing samples.";
  byId("scale-label").textContent = pooled ?
    "Log scale · SmartCore is shorter below 1×; Linfa is shorter above 1×." :
    "Log scale · shorter times are farther left.";
  byId("timings-download").firstChild.nodeValue = pooled ? "Download pooled CSV " : "Download timings CSV ";
  chart.replaceChildren();

  if (pooled) {
    drawPools(category);
    return;
  }

  chart.setAttribute("aria-label", "Comparison of training times");
  const measuredAtSize = data.measurements.filter((row) => row.size === size);
  const visible = measuredAtSize.filter((row) => !category || row.category === category);
  byId("case-description").textContent = describeSize(size) + " · " + visible.length +
    (visible.length === 1 ? " comparison" : " comparisons");
  if (visible.length) {
    const scale = makeScale(measuredAtSize);
    chart.append(chartAxis(scale), ...visible.map((row) => caseRow(row, scale)));
  } else {
    chart.append(element("p", "empty", "No timings are available for this selection."));
  }

  const notes = [];
  if (measuredAtSize.length) {
    const available = new Set(visible.map((row) => row.algorithm));
    const missing = [...new Set(data.measurements
      .filter((row) => (!category || row.category === category) && !available.has(row.algorithm))
      .map((row) => row.algorithm))];
    if (missing.length) {
      notes.push(new Intl.ListFormat("en-US").format(missing) +
        (missing.length === 1 ? " is not measured" : " are not measured") + " at this tier; see methodology for workload caps.");
    }
  }
  if (data.preview) notes.push(previewNote());
  if (visible.length) notes.push("Open an algorithm for timing ranges, pass order, confidence intervals, and ratios.");
  byId("results-note").textContent = notes.join(" ");
}

function parseQuality() {
  const rows = [];
  for (const line of data.quality) {
    const match = /^(.+?) \(([^)]+)\): (.+)$/.exec(line);
    if (match) rows.push({ algorithm: match[1], size: match[2], result: match[3] });
  }
  return rows;
}

function showQuality() {
  const rows = parseQuality();
  if (!rows.length) return;
  byId("quality").hidden = false;
  const algorithms = new Set(rows.map((row) => row.algorithm));
  const sizes = new Set(rows.map((row) => row.size));
  const overview = [
    [rows.length, "quality gates passed"],
    [algorithms.size, "algorithms checked"],
    [sizes.size, "dataset sizes covered"],
  ];
  for (const [value, label] of overview) {
    const card = element("article");
    card.append(element("strong", "", integer.format(value)), element("span", "", label));
    byId("quality-overview").append(card);
  }

  const grouped = new Map();
  for (const row of rows) {
    if (!grouped.has(row.algorithm)) grouped.set(row.algorithm, []);
    grouped.get(row.algorithm).push(row);
  }
  for (const [algorithm, checks] of grouped) {
    const group = element("details", "quality-group");
    const summary = element("summary");
    summary.append(element("strong", "", algorithm), element("span", "", checks.length + " passed"));
    const details = element("div", "quality-details");
    for (const check of checks) {
      const result = element("p");
      result.append(element("strong", "", check.size + " · "), check.result);
      details.append(result);
    }
    group.append(summary, details);
    byId("quality-results").append(group);
  }
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

function saveCsv(filename, rows) {
  const csv = rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  const uri = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = uri;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(uri);
}

function timingCsv() {
  const size = filters.elements.size.value;
  const category = filters.elements.category.value;
  if (size === "Pooled") {
    const bySize = filters.elements.group.value === "size";
    const rows = [["group", "smartcore_divided_by_linfa", "algorithms", "measured_pairs"]];
    for (const pool of selectedPools(category, bySize)) {
      rows.push([pool.name, pool.ratio, pool.algorithms.map((item) => item.name).join("; "), pool.pairs]);
    }
    saveCsv("smartcore-vs-linfa-pooled.csv", rows);
    return;
  }

  const rows = [["algorithm", "category", "size", "rows", "features", "library", "version",
    "pass", "median_ns", "lower_95_ns", "upper_95_ns", "samples", "source_commit"]];
  for (const measurement of data.measurements.filter((row) =>
    row.size === size && (!category || row.category === category)
  )) {
    for (const library of libraries) {
      for (const pass of measurement.times[library.id].passes) {
        rows.push([
          measurement.algorithm, measurement.category, size, data.sizes[size].rows, data.sizes[size].features,
          library.name, provenance[library.version], pass.name, pass.median_ns, pass.lower_ns, pass.upper_ns,
          pass.samples, provenance["Source commit"] || provenance["Snapshot commit"] || "",
        ]);
      }
    }
  }
  saveCsv("smartcore-vs-linfa-timings.csv", rows);
}

function qualityCsv() {
  const rows = [["algorithm", "size", "result"]];
  for (const check of parseQuality()) rows.push([check.algorithm, check.size, check.result]);
  saveCsv("smartcore-vs-linfa-quality.csv", rows);
}

filters.addEventListener("change", drawChart);
byId("timings-download").addEventListener("click", timingCsv);
byId("quality-download").addEventListener("click", qualityCsv);
showRun();
drawChart();
showQuality();
byId("explorer").hidden = false;
byId("timings-download").hidden = false;
