#!/usr/bin/env python3
"""Measure the routed zvec CLI with nested wall-clock timers; compare an uninstrumented control."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

# Store and backend intervals nest. These five disjoint terms can be summed.
LIFECYCLE = ("native.initialize", "native.open", "native.close", "schema.build", "schema.validate")
LINE = re.compile(r"^ZG_PERF ([\w.]+) (\d+) (\d+)$", re.MULTILINE)


def contents(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def digest(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def tree_hashes(path):
    return {str(f.relative_to(path)): digest(f) for f in sorted(path.rglob("*")) if f.is_file()}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_one(mode, binary, workspace, request, expected, base, round_id, position, base_env):
    command = [str(binary), "--history", "search", "--mode", "direct", "--root", str(workspace)]
    env = base_env.copy()
    env.pop("ZG_BENCHMARK_SINGLE_HANDLE", None)
    if mode == "single":
        env["ZG_BENCHMARK_SINGLE_HANDLE"] = "1"
    start = time.perf_counter_ns()
    result = subprocess.run(command, env=env, input=request, capture_output=True, timeout=120)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    path = base / f"r{round_id:02d}-{mode}"
    path.with_suffix(".stderr").write_bytes(result.stderr)
    path.with_suffix(".json.gz").write_bytes(gzip.compress(result.stdout, mtime=0))
    result.check_returncode()
    reply = json.loads(result.stdout)
    for key in ("snapshot", "hits", "candidates", "context"):
        if reply[key] != expected[key]:
            raise ValueError(f"{round_id}/{mode}: {key} differs from the original receipt")
    vector = reply["vector"]
    if vector["embedded_parts"] or vector["cached_parts"] != expected["vector"]["cached_parts"]:
        raise ValueError(f"{round_id}/{mode}: cache differs from the recorded query")
    spans = [{"name": m[1], "start_ns": int(m[2]), "stop_ns": int(m[3])}
             for m in LINE.finditer(result.stderr.decode())]
    by_name = {}
    for item in spans:
        times = by_name.setdefault(item["name"], [])
        times.append((item["stop_ns"] - item["start_ns"]) / 1e6)
    if (mode != "control") != bool(spans):
        raise ValueError(f"{round_id}/{mode}: unexpected presence/absence of timers")
    if mode in ("single", "reopen"):
        expected_opens = 1 if mode == "single" else 5
        if len(by_name.get("native.open", ())) != expected_opens or len(by_name.get("native.close", ())) != expected_opens:
            raise ValueError(f"{mode} did not have the expected {expected_opens} opens/closes")
    lifecycle = sum(sum(by_name.get(name, ())) for name in LIFECYCLE)
    record = {"round": round_id, "position": position, "mode": mode, "elapsed_ms": elapsed_ms,
              "command": command, "counts": {k: len(v) for k, v in by_name.items()},
              "sum_ms": {k: sum(v) for k, v in by_name.items()}, "spans": spans}
    if spans:
        record["lifecycle_ms"] = lifecycle
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="instrumented zg")
    arm = parser.add_mutually_exclusive_group(required=True)
    arm.add_argument("--control", type=Path, help="ordinary zvec zg, for instrumentation overhead")
    arm.add_argument("--one-handle", action="store_true", help="compare per-stage opens with one request-scoped handle in the same diagnostic executable")
    parser.add_argument("--workspace", type=Path, required=True, help="already migrated zvec workspace (copied)")
    parser.add_argument("--request", type=Path, required=True, help="one search request JSON or receipt")
    parser.add_argument("--expected", type=Path, required=True, help="response JSON or receipt, optionally gzip")
    parser.add_argument("--out", type=Path, required=True, help="new destination")
    parser.add_argument("--model-cache", type=Path, help="offline Potion cache to copy into the private work directory")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    req = contents(args.request)
    req = req.get("request", req)
    if req.get("embedding") != "local/potion-retrieval-32m" or req.get("allow_remote_history"):
        parser.error("expected the offline local Potion request")
    expected = contents(args.expected)
    expected = expected.get("response", expected)
    src = args.workspace.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(src) or not (src / ".zvec-grep/history/events.zvec").is_dir():
        parser.error("use an already migrated workspace and a separate destination")
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    if args.model_cache is not None:
        cache = args.model_cache.resolve(strict=True)
        if out.is_relative_to(cache):
            parser.error("place --out outside the original model cache")
        shutil.copytree(cache, out / "models")
        for sub in ["home", "tmp"]:
            (out / sub).mkdir()
        env = {"HOME": str(out/"home"), "TMPDIR": str(out/"tmp"),
               "PATH": os.environ.get("PATH", os.defpath), "LANG": "en_US.UTF-8",
               "ZVEC_GREP_HOME": str(out/"home/.zvec-grep"),"ZVEC_GREP_MODEL_CACHE": str(out/"models")}
    workspace = out / "workspace"
    before = tree_hashes(src)
    shutil.copytree(src, workspace)
    if tree_hashes(workspace) != before:
        raise RuntimeError("copied fixture differs from the source")
    if args.one_handle:
        (workspace / ".zvec-grep/history/filter-perf-disposable").touch(exist_ok=False)
    binary = args.binary.resolve(strict=True)
    bins = ({"reopen": binary, "single": binary} if args.one_handle
            else {"control": args.control.resolve(strict=True), "timed": binary})
    save(out / "input.json", req)
    save(out / "manifest.json", {"binaries": {k: {"path": str(p), "sha256": digest(p)} for k,p in bins.items()},
         "expected_sha256": digest(args.expected), "workspace_before": before, "origin_workspace": str(src), "rounds": args.repeats,
         "platform": platform.platform(), "intervals": "nested; only disjoint intervals may be summed"})
    records = []
    for i in range(args.repeats):
        modes = list(bins) if i % 2 == 0 else list(reversed(bins))
        for pos, mode in enumerate(modes):
            row = run_one(mode, bins[mode], workspace, json.dumps(req).encode(), expected, out, i, pos, env)
            records.append(row)
            with (out / "runs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    if tree_hashes(src) != before:
        raise RuntimeError("source workspace changed during this run")
    name_a, name_b = list(bins)
    by_mode = {mode: [r for r in records if r["mode"] == mode] for mode in bins}
    median = statistics.median
    stats = {
        "rounds": args.repeats, "source_intact": True,
        "median_ms": {mode: median(r["elapsed_ms"] for r in rows) for mode, rows in by_mode.items()},
        f"median_paired_{name_b}_minus_{name_a}_ms": median(
            b["elapsed_ms"] - a["elapsed_ms"] for a, b in zip(by_mode[name_a], by_mode[name_b])
        ),
        "per_arm": {}
    }
    for mode, rows in by_mode.items():
        if not rows[0]["counts"]:
            continue
        stats["per_arm"][mode] = {
            "median_lifecycle_ms": median(r["lifecycle_ms"] for r in rows),
            "median_sum_ms_per_request": {
                k: median(r["sum_ms"].get(k, 0) for r in rows)
                for k in sorted(set().union(*(r["sum_ms"].keys() for r in rows)))},
            "counts_each_run": [r["counts"] for r in rows],
        }
    save(out / "summary.json", stats)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
