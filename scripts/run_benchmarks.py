#!/usr/bin/env python3
"""Check model parity, measure both execution orders, and save the run."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from build_site import DATA, PASSES, ROOT, render, write_snapshot


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def run(report, output, site, preview):
    report, output, site = report.resolve(), output.resolve(), site.resolve()
    report.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}

    # Keep both passes on the same available logical CPU on Linux.
    cpu = None
    if hasattr(os, "sched_getaffinity"):
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})

    quality = subprocess.run(
        ["cargo", "test", "--release", "--locked", "--", "--show-output", "--test-threads=1"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (report / "tests.log").write_text(quality.stdout)
    print(quality.stdout, flush=True)
    quality.check_returncode()
    checks = [
        line.removeprefix("Benchmark quality | ")
        for line in quality.stdout.splitlines()
        if line.startswith("Benchmark quality | ")
    ]
    (report / "quality.txt").write_text("\n".join(checks) + "\n")

    warmup, measurement, samples, resamples = (
        ("0.1", "0.25", "10", "1000") if preview else ("1", "2", "30", "100000")
    )
    command = [
        "cargo", "bench", "--locked", "--bench", "my_benchmark", "--",
        "--warm-up-time", warmup, "--measurement-time", measurement,
        "--sample-size", samples, "--nresamples", resamples,
    ]
    if preview:
        command.append("/(Small|Medium)/")

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = capture("git", "status", "--porcelain", "--untracked-files=no")
    revision = capture("git", "rev-parse", "HEAD")
    cpu_model = platform.processor()
    if platform.system() == "Linux":
        match = re.search(r"^model name\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.M)
        if match:
            cpu_model = match[1]
    elif platform.system() == "Darwin":
        cpu_model = capture("sysctl", "-n", "machdep.cpu.brand_string")

    provenance = [
        f"Generated (UTC): {generated}",
        f"Source commit: {revision}",
        f"Tracked files: {'modified' if status else 'clean'}",
        f"Mode: {'preview' if preview else 'full'}",
        f"Operating system: {platform.platform()}",
        f"Model name: {cpu_model}",
        f"Logical CPU affinity: {cpu if cpu is not None else 'operating system default'}",
        "Rayon threads: 1",
        f"Rust toolchain: {capture('rustc', '--version')}",
        capture("rustc", "-vV"),
        f"RUSTFLAGS: {env.get('RUSTFLAGS', '')}",
        f"CARGO_ENCODED_RUSTFLAGS: {env.get('CARGO_ENCODED_RUSTFLAGS', '').replace(chr(31), ' ')}",
        f"Criterion sampling: flat, {warmup} s warm-up, {measurement} s target measurement, "
        f"{samples} samples per case per pass (10 for extra-large cases and large Gaussian Naive Bayes)",
        f"Criterion resamples per case per pass: {resamples}",
        "Pass order: smart-first, linfa-first",
        capture("cargo", "tree", "--locked", "--depth", "1", "--prefix", "none", "--color", "never"),
    ]
    if "GITHUB_RUN_ID" in env:
        provenance.append(
            f"Workflow run: {env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}"
            f"/actions/runs/{env['GITHUB_RUN_ID']}"
        )
    (report / "provenance.txt").write_text("\n".join(provenance) + "\n")

    for order in PASSES:
        pass_env = {**env, "CRITERION_HOME": str(report / order)}
        pass_env.pop("BENCHMARK_LINFA_FIRST", None)
        if order == "linfa-first":
            pass_env["BENCHMARK_LINFA_FIRST"] = "1"
        print(f"Benchmark pass: {order}", flush=True)
        subprocess.run(command, cwd=ROOT, env=pass_env, check=True)

    write_snapshot(report, output, preview)
    print(render(output, site))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--site", type=Path, default=ROOT / "dist" / "index.html")
    parser.add_argument("--preview", action="store_true", help="Run the shorter small/medium protocol")
    args = parser.parse_args()
    (ROOT / "target").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="benchmark-run-", dir=ROOT / "target") as directory:
        # Criterion expects its destination not to exist yet.
        report = Path(directory) / "criterion"
        run(report, args.output, args.site, args.preview)
