"""Render the saved benchmark run into a self-contained page."""

import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean
import tomllib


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
    "Extra large": (100_000, 100),
}
SMALL_MEDIUM_ONLY = {
    "Support Vector Regression",
    "Support Vector Classification",
    "Hierarchical Clustering",
}
THROUGH_LARGE_ONLY = {
    "Gaussian Naive Bayes",
    "DBSCAN Clustering",
}
LIBRARIES = {"Smart": "SmartCore", "Linfa": "Linfa"}
PASSES = {"smart-first": "SmartCore first", "linfa-first": "Linfa first"}
HISTORICAL_GROUPS = {
    "Decision Tree Classification": "Classification",
    "Random Forest Classification": "Classification",
}
ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DATA = ROOT / "data" / "run.json"
OPERATIONS = ROOT / "data" / "operations.json"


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


def load_measurements(report, groups, sample_count=None):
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
        reduced = size == "Extra large" or (algorithm, size) == ("Gaussian Naive Bayes", "Large")
        count = 10 if sample_count and reduced else sample_count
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
        if (size in ("Small", "Medium")
            or (not preview and size == "Large" and algorithm not in SMALL_MEDIUM_ONLY)
            or (not preview and size == "Extra large"
                and algorithm not in SMALL_MEDIUM_ONLY | THROUGH_LARGE_ONLY))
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
            passes.append({"name": PASSES.get(order, "Historical run"), **measurement})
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


def algorithm_ratios(measurements, ratio_field="ratio"):
    by_algorithm = {}
    for case in measurements:
        by_algorithm.setdefault(case["algorithm"], []).append(case)

    algorithms = []
    for name, cases in by_algorithm.items():
        ratios = [case[ratio_field] for case in cases]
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


def pool_measurements(measurements, ratio_field="ratio"):
    algorithms = algorithm_ratios(measurements, ratio_field)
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


def pool_sizes(measurements, ratio_field="ratio"):
    by_task = {category: [] for category in ("", *dict.fromkeys(GROUPS.values()))}
    for size in SIZES:
        algorithms = algorithm_ratios(
            (case for case in measurements if case["size"] == size), ratio_field
        )
        for category, pools in by_task.items():
            members = [algorithm for algorithm in algorithms if not category or algorithm["category"] == category]
            if members:
                pools.append(pool_summary(size, members))
    return by_task


def build_snapshot(report, preview):
    historical = preview and (report / "report/index.html").is_file()
    groups = {**GROUPS, **HISTORICAL_GROUPS} if historical else GROUPS
    provenance = load_provenance(report / "provenance.txt")
    quality_file = report / "quality.txt"
    quality = quality_file.read_text().splitlines() if quality_file.is_file() else []
    if historical:
        runs = {"historical": load_measurements(report, groups)}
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
            cases = load_measurements(report / order, groups, 10 if preview else 30)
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
    return data

def write_snapshot(report, output=DATA, preview=False):
    data = build_snapshot(report, preview)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n")
    return data


def with_operations(data):
    operations = json.loads(OPERATIONS.read_text())
    measured = {
        (item["algorithm"], item["size"], item["library"]): item
        for item in operations["measurements"]
    }
    expected = {
        (case["algorithm"], case["size"], library)
        for case in data["measurements"]
        for library in LIBRARIES
    }
    actual = set(measured)
    if not expected.issubset(actual) or (not data.get("preview") and actual != expected):
        raise ValueError("Retired-instruction coverage does not match the timing snapshot")
    for case in data["measurements"]:
        case["operations"] = {}
        for library in LIBRARIES:
            operation = measured[(case["algorithm"], case["size"], library)]
            case["operations"][library] = {
                key: operation[key]
                for key in ("iterations", "duration_ns", "counter_samples",
                            "retired_instructions", "instructions_per_fit")
            }
        case["operation_ratio"] = (
            case["operations"]["Smart"]["instructions_per_fit"]
            / case["operations"]["Linfa"]["instructions_per_fit"]
        )
    data["operation_pools"] = pool_measurements(data["measurements"], "operation_ratio")
    data["operation_size_pools"] = pool_sizes(data["measurements"], "operation_ratio")
    data["operation_environment"] = {
        **operations["environment"],
        "counter": operations["counter"],
        "sampling_interval_ns": operations["sampling_interval_ns"],
    }
    return data


def render(data_path=DATA, output=ROOT / "dist" / "index.html"):
    data = with_operations(json.loads(data_path.read_text()))
    for field in ("provenance", "measurements", "pools", "size_pools", "quality", "sizes"):
        if field not in data:
            raise ValueError(f"Saved run is missing {field}")
    embedded = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    package = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]
    html = (SITE / "index.html").read_text()
    html = html.replace("/* VERSION */", package["version"])
    html = html.replace("/* STYLES */", (SITE / "style.css").read_text())
    html = html.replace("/* RESULTS */", embedded.replace("<", "\\u003c"))
    html = html.replace("/* EXPLORER */", (SITE / "app.js").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "index.html")
    args = parser.parse_args()
    print(render(args.data, args.output))
