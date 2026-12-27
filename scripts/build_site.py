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
    "Decision Tree Classification": "Classification",
    "Random Forest Classification": "Classification",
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


def sample_times(sample, case):
    iters, times = sample["iters"], sample["times"]
    if len(times) < 10 or len(iters) != len(times):
        raise ValueError(f"Expected matching iteration counts and at least 10 samples for {case}")
    if not all(math.isfinite(value) and value > 0 for value in (*iters, *times)):
        raise ValueError(f"Invalid sample data for {case}")
    return [elapsed / count for elapsed, count in zip(times, iters)]


def load_measurements(report, preview):
    cases = {}
    for path in sorted(report.glob("*/*/new/benchmark.json")):
        metadata = json.loads(path.read_text())
        algorithm = metadata["group_id"]
        size, library = metadata["function_id"].split("/")
        if algorithm not in GROUPS or size not in SIZES or library not in LIBRARIES:
            raise ValueError(f"Unrecognized benchmark case: {metadata['full_id']}")
        median = json.loads(path.with_name("estimates.json").read_text())["median"]
        interval = median["confidence_interval"]
        sample = json.loads(path.with_name("sample.json").read_text())
        values = [interval["lower_bound"], median["point_estimate"], interval["upper_bound"]]
        if not all(math.isfinite(value) and value > 0 for value in values) or values != sorted(values):
            raise ValueError(f"Invalid timing estimate for {metadata['full_id']}")
        if not math.isclose(interval["confidence_level"], 0.95):
            raise ValueError(f"Expected a 95% interval for {metadata['full_id']}")
        observations = sample_times(sample, metadata["full_id"])
        box = box_summary(observations)
        if not math.isclose(box["median"], values[1], rel_tol=1e-12):
            raise ValueError(f"Sample median disagrees with Criterion for {metadata['full_id']}")
        report_path = path.parents[1] / "report/index.html"
        if not report_path.is_file():
            raise ValueError(f"Missing Criterion case report for {metadata['full_id']}")
        if not preview and (
            sample.get("sampling_mode") != "Flat"
            or not (report_path.parent / "iteration_times.svg").is_file()
        ):
            raise ValueError(f"Missing flat-sampling iteration-time plot for {metadata['full_id']}")
        pair = cases.setdefault((algorithm, size), {})
        if library in pair:
            raise ValueError(f"Duplicate benchmark case: {metadata['full_id']}")
        pair[library] = {
            "lower_ns": values[0],
            "median_ns": values[1],
            "upper_ns": values[2],
            "samples": len(observations),
            "box": box,
            "url": "criterion/" + quote(report_path.relative_to(report).as_posix()),
        }
    for case, pair in cases.items():
        if set(pair) != set(LIBRARIES):
            raise ValueError(f"Case must have measurements for both libraries: {case}")
    if not cases:
        raise ValueError("No paired Criterion measurements found")
    return cases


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
        ratios = [
            case["times"]["Smart"]["median_ns"] / case["times"]["Linfa"]["median_ns"]
            for case in cases
        ]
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
    cases = load_measurements(report, preview)
    expected = {
        (algorithm, size)
        for algorithm in GROUPS
        for size in SIZES
        if size != "Large" or algorithm not in SMALL_MEDIUM_ONLY
    }
    if not preview and set(cases) != expected:
        raise ValueError(f"Incomplete production run. Missing {sorted(expected - cases)}; extra {sorted(cases.keys() - expected)}")

    provenance = load_provenance(report / "provenance.txt")
    quality_file = report / "quality.txt"
    if not preview and (
        not quality_file.is_file()
        or any(key not in provenance for key in ("Source commit", "Generated (UTC)", "smartcore", "linfa", "criterion"))
    ):
        raise ValueError("A production report needs run provenance, dependency versions and quality checks")
    quality = quality_file.read_text().splitlines() if quality_file.is_file() else []
    if not preview:
        missing_quality = [
            algorithm for algorithm in GROUPS
            if not any(line.startswith(f"{algorithm} (") or
                       (algorithm == "DBSCAN Clustering" and line.startswith("DBSCAN ("))
                       for line in quality)
        ]
        if missing_quality:
            raise ValueError(f"Missing model quality checks: {', '.join(missing_quality)}")

    measurements = [
        {"algorithm": algorithm, "category": category, "size": size, "times": cases[(algorithm, size)]}
        for algorithm, category in GROUPS.items()
        for size in SIZES
        if (algorithm, size) in cases
    ]
    data = {
        "preview": preview,
        "provenance": provenance,
        "measurements": measurements,
        "pools": pool_measurements(measurements),
        "size_pools": pool_sizes(measurements),
        "quality": quality,
        "sizes": {name: {"rows": rows, "features": features} for name, (rows, features) in SIZES.items()},
    }

    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(report, output / "criterion")
    asset_hash = sha256()
    for asset in ("styles.css", "app.js"):
        content = (SITE / asset).read_bytes()
        (output / asset).write_bytes(content)
        asset_hash.update(content)

    html = (SITE / "index.html").read_text()
    embedded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    html = html.replace("<!--ASSET_VERSION-->", asset_hash.hexdigest()[:12]).replace("<!--BENCHMARK_DATA-->", embedded)
    (output / "index.html").write_text(html)

    with (output / "timings.csv").open("w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["algorithm", "category", "size", "rows", "features", "library", "version",
                       "median_ns", "lower_95_ns", "upper_95_ns", "samples", "source_commit"])
        for case in measurements:
            for library, name in LIBRARIES.items():
                time = case["times"][library]
                size = case["size"]
                rows.writerow([case["algorithm"], case["category"], size, *SIZES[size], name,
                               provenance.get(name.lower(), ""), time["median_ns"], time["lower_ns"],
                               time["upper_ns"], time["samples"], provenance.get("Source commit", "")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true", help="Allow a historical or partial run")
    args = parser.parse_args()
    build(args.report, args.output, args.preview)
