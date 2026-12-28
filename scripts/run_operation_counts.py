#!/usr/bin/env python3
"""Measure retired instructions inside signposted model-fit batches on macOS."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "operations.json"
OPTIONS = ROOT / "scripts" / "cpu-counter-options.json"
SUBSYSTEM = "com.cmccomb.smartcore-vs-linfa"
ALGORITHMS = {
    "linear_regression": "Linear Regression",
    "ridge_regression": "Ridge Regression",
    "lasso_regression": "Lasso Regression",
    "elastic_net": "Elastic Net",
    "support_vector_regression": "Support Vector Regression",
    "logistic_regression": "Logistic Regression",
    "decision_stump": "Decision Stump Classification",
    "gaussian_naive_bayes": "Gaussian Naive Bayes",
    "bernoulli_naive_bayes": "Bernoulli Naive Bayes",
    "multinomial_naive_bayes": "Multinomial Naive Bayes",
    "support_vector_classification": "Support Vector Classification",
    "k_means": "K-Means Clustering",
    "dbscan": "DBSCAN Clustering",
    "hierarchical_clustering": "Hierarchical Clustering",
    "pca": "PCA",
    "svd": "SVD",
}
SIZES = {
    "small": "Small",
    "medium": "Medium",
    "large": "Large",
    "extra_large": "Extra large",
}


def developer_environment():
    env = os.environ.copy()
    selected = subprocess.run(
        ["xcode-select", "-p"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if not (Path(selected) / "usr" / "bin" / "xctrace").exists():
        full_xcode = Path("/Applications/Xcode.app/Contents/Developer")
        if full_xcode.is_dir():
            env["DEVELOPER_DIR"] = str(full_xcode)
    probe = subprocess.run(
        ["xcrun", "--find", "xctrace"], env=env, capture_output=True, text=True
    )
    if probe.returncode:
        raise RuntimeError("Xcode with xctrace is required for retired-instruction counts")
    return env


def capture(command, *, env=None):
    return subprocess.check_output(command, cwd=ROOT, env=env, text=True).strip()


def xctrace_json(env, trace, *arguments):
    return json.loads(capture(["xcrun", "xctrace", *arguments, str(trace), "--format", "json"], env=env))


def counter_value(cell):
    formatted = cell.get("formatted", "n/a")
    if formatted == "n/a":
        return None
    number = formatted.strip("()").replace(",", "")
    if not number.isdigit():
        raise ValueError(f"Expected one fixed counter, found {formatted!r}")
    return int(number)


def expected_cases():
    run = json.loads((ROOT / "data" / "run.json").read_text())
    reverse_algorithms = {name: slug for slug, name in ALGORITHMS.items()}
    reverse_sizes = {name: slug for slug, name in SIZES.items()}
    return {
        (reverse_algorithms[item["algorithm"]], reverse_sizes[item["size"]], library)
        for item in run["measurements"]
        for library in ("Smart", "Linfa")
    }


def run(output):
    if platform.system() != "Darwin":
        raise RuntimeError("Apple CPU Counters require a macOS runner")
    env = developer_environment()
    env["RAYON_NUM_THREADS"] = "1"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", "operation_counts"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    binary = ROOT / "target" / "release" / "operation_counts"

    measurements = []
    pattern = re.compile(r"^case=([^ ]+) iterations=([0-9,]+)$")
    with tempfile.TemporaryDirectory(prefix="operation-counts-", dir=ROOT / "target") as temporary:
        for index, size_slug in enumerate(SIZES, 1):
            trace_dir = Path(temporary) / f"trace-{index}"
            trace_dir.mkdir()
            print(f"[{index}/{len(SIZES)}] {SIZES[size_slug]}", flush=True)
            subprocess.run(
                [
                    "xcrun", "xctrace", "record", "--template", "CPU Counters",
                    "--recording-options", str(OPTIONS), "--output", str(trace_dir),
                    "--launch", "--", str(binary), size_slug,
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
            traces = list(trace_dir.glob("*.trace"))
            if len(traces) != 1:
                raise ValueError(f"Expected one trace, found {len(traces)}")
            trace = traces[0]
            regions = xctrace_json(
                env, trace, "show", "--track", "Points of Interest",
                "--list", "List: Regions of Interest", "--input",
            )["rows"]
            tracks = capture(
                ["xcrun", "xctrace", "list", "tracks", str(trace), "--type", "Process"],
                env=env,
            ).splitlines()
            process_tracks = [track for track in tracks if track.startswith(f"{binary.name} (")]
            if len(process_tracks) != 1:
                raise ValueError(f"Expected one {binary.name} process track, found {process_tracks}")
            counters = xctrace_json(
                env, trace, "show", "--track", process_tracks[0], "--list", "Counters", "--input",
            )["rows"]
            samples = []
            for row in counters:
                columns = row["columns"]
                value = counter_value(columns["Counter Value Array"])
                if value is not None:
                    samples.append((columns["Sample Time"]["value"], value))

            for row in regions:
                columns = row["columns"]
                if columns["Subsystem"].get("formatted") != SUBSYSTEM:
                    continue
                match = pattern.match(columns["Start Message"]["formatted"])
                if not match:
                    raise ValueError(f"Unrecognized signpost message: {columns['Start Message']}")
                algorithm_slug, measured_size, library = match.group(1).split("|")
                iterations = int(match.group(2).replace(",", ""))
                start = columns["Start"]["value"]
                duration = columns["Duration"]["value"]
                end = start + duration
                values = [value for timestamp, value in samples if start <= timestamp <= end]
                if not values:
                    raise ValueError(f"No counter samples inside {match.group(1)}")
                total = sum(values)
                measurements.append({
                    "algorithm": ALGORITHMS[algorithm_slug],
                    "size": SIZES[measured_size],
                    "library": library,
                    "iterations": iterations,
                    "duration_ns": duration,
                    "counter_samples": len(values),
                    "retired_instructions": total,
                    "instructions_per_fit": total / iterations,
                })

    actual = {
        (
            next(slug for slug, name in ALGORITHMS.items() if name == item["algorithm"]),
            next(slug for slug, name in SIZES.items() if name == item["size"]),
            item["library"],
        )
        for item in measurements
    }
    expected = expected_cases()
    if actual != expected:
        raise ValueError(f"Operation coverage mismatch. Missing {sorted(expected - actual)}; extra {sorted(actual - expected)}")

    result = {
        "schema_version": 1,
        "counter": "FIXED_INSTRUCTIONS",
        "sampling_interval_ns": 1_000_000,
        "environment": {
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cpu": capture(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "architecture": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "xctrace": capture(["xcrun", "xctrace", "version"], env=env),
            "compiler": capture(["rustc", "--version"]),
            "source_commit": capture(["git", "rev-parse", "HEAD"]),
            "tracked_files": "modified" if capture(["git", "status", "--porcelain", "--untracked-files=no"]) else "clean",
            "threads": 1,
        },
        "measurements": sorted(
            measurements,
            key=lambda item: (item["algorithm"], item["size"], item["library"]),
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output.resolve())
