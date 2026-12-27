"""Build the benchmark site from a Criterion report directory."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from statistics import geometric_mean
from urllib.parse import quote


GROUPS = {
    "Linear Regression": "Regression",
    "Ridge Regression": "Regression",
    "Lasso Regression": "Regression",
    "Elastic Net": "Regression",
    "Support Vector Regression": "Regression",
    "Logistic Regression": "Classification",
    "Decision Stump Classification": "Classification",
    "Gaussian Naive Bayes": "Classification",
    "Bernoulli Naive Bayes": "Classification",
    "Multinomial Naive Bayes": "Classification",
    "Support Vector Classification": "Classification",
    "K-Means Clustering": "Clustering",
    "DBSCAN Clustering": "Clustering",
    "Hierarchical Clustering": "Clustering",
    "PCA": "Dimensionality reduction",
    "SVD": "Dimensionality reduction",
}
SIZES = {
    "Small": (100, 10),
    "Medium": (1_000, 50),
    "Large": (10_000, 100),
}
SMALL_MEDIUM_ONLY = {
    "Support Vector Regression",
    "Support Vector Classification",
    "Hierarchical Clustering",
}
LIBRARIES = {"Smart": "SmartCore", "Linfa": "Linfa"}
PASSES = {"smart-first": "SmartCore first", "linfa-first": "Linfa first"}
HISTORICAL_GROUPS = {
    "Decision Tree Classification": "Classification",
    "Random Forest Classification": "Classification",
}
SITE = Path(__file__).resolve().parents[1] / "site"


def box_summary(values):
    ordered = sorted(values)

    def percentile(fraction):
        index = (len(ordered) - 1) * fraction
        lower, upper = math.floor(index), math.ceil(index)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    q1, median, q3 = (percentile(fraction) for fraction in (0.25, 0.5, 0.75))
    reach = 1.5 * (q3 - q1)
    lower_fence, upper_fence = q1 - reach, q3 + reach
    inside = [value for value in ordered if lower_fence <= value <= upper_fence]
    return {
        "lower": inside[0],
        "q1": q1,
        "median": median,
        "q3": q3,
        "upper": inside[-1],
        "outliers": [value for value in ordered if value < lower_fence or value > upper_fence],
    }


def read_samples(sample, case, expected_samples):
    iters, times = sample["iters"], sample["times"]
    if len(times) != len(iters) or len(times) < 10:
        raise ValueError(f"Expected matching iteration counts and at least 10 samples for {case}")
    if not all(math.isfinite(value) and value > 0 for value in (*iters, *times)):
        raise ValueError(f"Invalid sample data for {case}")
    if not all(count == int(count) for count in iters):
        raise ValueError(f"Fractional iteration count for {case}")
    if expected_samples is not None and (
        sample.get("sampling_mode") != "Flat" or len(set(iters)) != 1 or len(times) != expected_samples
    ):
        raise ValueError(f"Expected {expected_samples} flat samples for {case}")
    return [{"iterations": int(count), "elapsed_ns": elapsed, "ns_per_iteration": elapsed / count}
            for elapsed, count in zip(times, iters)]


def load_measurements(report, prefix, groups, sample_count=None):
    cases = {}
    for path in sorted(report.glob("*/*/new/benchmark.json")):
        metadata = json.loads(path.read_text())
        algorithm = metadata["group_id"]
        size, library = metadata["function_id"].split("/")
        case_id = metadata["full_id"]
        if algorithm not in groups or size not in SIZES or library not in LIBRARIES:
            raise ValueError(f"Unrecognized benchmark case: {case_id}")
        median = json.loads(path.with_name("estimates.json").read_text())["median"]
        interval = median["confidence_interval"]
        sample = json.loads(path.with_name("sample.json").read_text())
        values = [interval["lower_bound"], median["point_estimate"], interval["upper_bound"]]
        if not all(math.isfinite(value) and value > 0 for value in values) or values != sorted(values):
            raise ValueError(f"Invalid timing estimate for {case_id}")
        if not math.isclose(interval["confidence_level"], 0.95):
            raise ValueError(f"Expected a 95% interval for {case_id}")
        count = 10 if sample_count and (algorithm, size) == ("Gaussian Naive Bayes", "Large") else sample_count
        samples = read_samples(sample, case_id, count)
        box = box_summary([sample["ns_per_iteration"] for sample in samples])
        if not math.isclose(box["median"], values[1], rel_tol=1e-12):
            raise ValueError(f"Sample median disagrees with Criterion for {case_id}")
        report_path = path.parents[1] / "report/index.html"
        if not report_path.is_file():
            raise ValueError(f"Missing Criterion case report for {case_id}")
        if sample_count is not None and not (report_path.parent / "iteration_times.svg").is_file():
            raise ValueError(f"Missing flat-sampling iteration-time plot for {case_id}")
        pair = cases.setdefault((algorithm, size), {})
        if library in pair:
            raise ValueError(f"Duplicate benchmark case: {case_id}")
        pair[library] = {
            "lower_ns": values[0],
            "median_ns": values[1],
            "upper_ns": values[2],
            "samples": len(samples),
            "url": prefix + quote(report_path.relative_to(report).as_posix()),
            "observations": samples,
        }
    for case, pair in cases.items():
        if set(pair) != set(LIBRARIES):
            raise ValueError(f"Case must have measurements for both libraries: {case}")
    if not cases:
        raise ValueError("No paired Criterion measurements found")
    return cases


def expected_cases(preview):
    return {
        (algorithm, size)
        for algorithm in GROUPS
        for size in SIZES
        if size != "Large" or (not preview and algorithm not in SMALL_MEDIUM_ONLY)
    }


def verify_quality(lines, expected):
    seen = set()
    for line in lines:
        algorithm, separator, detail = line.partition(" (")
        if not separator or "): " not in detail:
            raise ValueError(f"Unrecognized quality check: {line}")
        size = detail.split("): ", 1)[0]
        case = (algorithm, size)
        if case in seen:
            raise ValueError(f"Duplicate model quality check: {case}")
        seen.add(case)
    if seen != expected:
        raise ValueError(f"Model quality coverage mismatch. Missing {sorted(expected - seen)}; extra {sorted(seen - expected)}")


def summarize(algorithm, category, size, pairs):
    times = {}
    for library in LIBRARIES:
        passes = []
        values = []
        for order, pair in pairs.items():
            measurement = pair[library]
            values.extend(sample["ns_per_iteration"] for sample in measurement["observations"])
            passes.append({"name": PASSES.get(order, "Historical run"), **{
                key: value for key, value in measurement.items() if key != "observations"
            }})
        box = box_summary(values)
        times[library] = {"box": box, "median_ns": box["median"], "passes": passes}
    ratios = [
        {"name": PASSES.get(order, "Historical run"),
         "ratio": pair["Smart"]["median_ns"] / pair["Linfa"]["median_ns"]}
        for order, pair in pairs.items()
    ]
    return {"algorithm": algorithm, "category": category, "size": size, "times": times,
            "ratio": geometric_mean(item["ratio"] for item in ratios), "pass_ratios": ratios}


def load_provenance(path):
    fields = {}
    for line in path.read_text().splitlines():
        label, separator, value = line.partition(":")
        if separator:
            fields[label] = value.strip()
        for crate in ("smartcore", "linfa", "criterion"):
            if line.startswith(f"{crate} v"):
                fields[crate] = line.split()[1].removeprefix("v")
    return fields


def algorithm_ratios(measurements):
    by_algorithm = {}
    for case in measurements:
        by_algorithm.setdefault(case["algorithm"], []).append(case)

    algorithms = []
    for name, cases in by_algorithm.items():
        ratios = [case["ratio"] for case in cases]
        algorithms.append({
            "name": name,
            "category": cases[0]["category"],
            "ratio": geometric_mean(ratios),
            "sizes": [case["size"] for case in cases],
        })

    return algorithms


def pool_summary(name, members):
    return {
        "name": name,
        "ratio": geometric_mean(algorithm["ratio"] for algorithm in members),
        "algorithms": members,
        "pairs": sum(len(algorithm["sizes"]) for algorithm in members),
    }


def pool_measurements(measurements):
    algorithms = algorithm_ratios(measurements)
    tasks = list(dict.fromkeys(GROUPS.values()))
    groups = [
        ("Overall", tasks),
        ("Supervised", ("Regression", "Classification")),
        ("Unsupervised", ("Clustering", "Dimensionality reduction")),
        *((task, (task,)) for task in tasks),
    ]
    pools = []
    for name, categories in groups:
        members = [algorithm for algorithm in algorithms if algorithm["category"] in categories]
        if members:
            pools.append(pool_summary(name, members))
    return pools


def pool_sizes(measurements):
    by_task = {category: [] for category in ("", *dict.fromkeys(GROUPS.values()))}
    for size in SIZES:
        algorithms = algorithm_ratios(case for case in measurements if case["size"] == size)
        for category, pools in by_task.items():
            members = [algorithm for algorithm in algorithms if not category or algorithm["category"] == category]
            if members:
                pools.append(pool_summary(size, members))
    return by_task


def build(report, output, preview):
    historical = preview and (report / "report/index.html").is_file()
    groups = {**GROUPS, **HISTORICAL_GROUPS} if historical else GROUPS
    provenance = load_provenance(report / "provenance.txt")
    quality_file = report / "quality.txt"
    quality = quality_file.read_text().splitlines() if quality_file.is_file() else []
    if historical:
        runs = {"historical": load_measurements(report, "criterion/", groups)}
    else:
        required = ("Source commit", "Generated (UTC)", "Mode", "Pass order", "smartcore", "linfa", "criterion")
        if any(not provenance.get(key) for key in required) or provenance["Mode"] != ("preview" if preview else "full"):
            raise ValueError("Missing or incompatible run provenance")
        if provenance["Pass order"] != ", ".join(PASSES):
            raise ValueError("Expected one pass in each library order")
        verify_quality(quality, expected_cases(preview=False))
        runs = {}
        expected = expected_cases(preview)
        for order in PASSES:
            prefix = "criterion/" if order == "smart-first" else "criterion/linfa-first/"
            cases = load_measurements(report / order, prefix, groups, 10 if preview else 30)
            if set(cases) != expected:
                raise ValueError(f"Incomplete {order} pass. Missing {sorted(expected - cases)}; extra {sorted(cases.keys() - expected)}")
            runs[order] = cases

    measurements = [
        summarize(algorithm, category, size, {
            order: cases[(algorithm, size)] for order, cases in runs.items()
        })
        for algorithm, category in groups.items()
        for size in SIZES
        if (algorithm, size) in next(iter(runs.values()))
    ]
    data = {
        "preview": preview,
        "historical": historical,
        "provenance": provenance,
        "measurements": measurements,
        "pools": pool_measurements(measurements),
        "size_pools": pool_sizes(measurements),
        "quality": quality,
        "sizes": {name: {"rows": rows, "features": features} for name, (rows, features) in SIZES.items()},
    }

    output.mkdir(parents=True, exist_ok=True)
    criterion = output / "criterion"
    shutil.copytree(report if historical else report / "smart-first", criterion)
    if not historical:
        shutil.copytree(report / "linfa-first", criterion / "linfa-first")
        for file in ("provenance.txt", "quality.txt"):
            shutil.copyfile(report / file, criterion / file)
    asset_hash = sha256()
    for asset in ("styles.css", "app.js"):
        content = (SITE / asset).read_bytes()
        (output / asset).write_bytes(content)
        asset_hash.update(content)

    html = (SITE / "index.html").read_text()
    embedded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    html = html.replace("<!--ASSET_VERSION-->", asset_hash.hexdigest()[:12]).replace("<!--BENCHMARK_DATA-->", embedded)
    (output / "index.html").write_text(html)

    columns = ["algorithm", "category", "size", "rows", "features", "library", "version"]
    revision = provenance.get("Source commit", provenance.get("Snapshot commit", ""))
    with (output / "timings.csv").open("w", newline="") as timings, (output / "samples.csv").open("w", newline="") as samples:
        timing_writer = csv.writer(timings)
        sample_writer = csv.writer(samples)
        timing_writer.writerow([*columns, "median_ns", "lower_95_ns", "upper_95_ns",
                                "samples", "source_commit", "pass"])
        sample_writer.writerow([*columns, "source_commit", "pass", "sample", "iterations",
                                "elapsed_ns", "ns_per_iteration"])
        for case in measurements:
            algorithm, size = case["algorithm"], case["size"]
            for order, cases in runs.items():
                for library, name in LIBRARIES.items():
                    time = cases[(algorithm, size)][library]
                    fields = [algorithm, case["category"], size, *SIZES[size], name,
                              provenance.get(name.lower(), "")]
                    timing_writer.writerow([*fields, time["median_ns"], time["lower_ns"],
                                            time["upper_ns"], time["samples"], revision, order])
                    for index, sample in enumerate(time["observations"], start=1):
                        sample_writer.writerow([*fields, revision, order, index, sample["iterations"],
                                                sample["elapsed_ns"], sample["ns_per_iteration"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true", help="Allow a historical or partial run")
    args = parser.parse_args()
    build(args.report, args.output, args.preview)
