#!/usr/bin/env python3
"""Replay a filtered LoCoMo request on two local zg CLIs, or time the native scalar APIs."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


def read_json(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def samples(values):
    ordered = sorted(values)
    return {"n": len(ordered), "median_ms": statistics.median(ordered),
            "min_ms": ordered[0], "p95_ms": ordered[math.ceil(.95 * len(ordered)) - 1],
            "max_ms": ordered[-1]}


def local_env(work, model_cache):
    # Avoid host provider credentials, per-user models and daemon configuration.
    home = work / "home"
    home.mkdir(exist_ok=True)
    tmp = work / "tmp"
    tmp.mkdir(exist_ok=True)
    return {"HOME": str(home), "PATH": os.environ.get("PATH", os.defpath),
            "TMPDIR": str(tmp), "LANG": "en_US.UTF-8",
            "ZVEC_GREP_HOME": str(home / ".zvec-grep"),
            "ZVEC_GREP_MODEL_CACHE": str(model_cache)}


def paired_run(bins, roots, args, out, work, query_dir):
    timed = read_json(query_dir / "query.json"), read_json(query_dir / "expected.json")
    if args.historical:
        priming = read_json(query_dir / "priming-query.json"), read_json(query_dir / "priming-expected.json")
        warmups, repeats = 3, 3
    else:
        priming, warmups, repeats = timed, args.warmup, args.repeats
    request = timed[0]
    print(f"Query: {request['query']}\nFilter: {json.dumps(request['filter'])}", flush=True)
    env = local_env(work, args.model_cache)
    trace_dir = out / "cli-traces"
    trace_dir.mkdir()
    rows = []
    for phase, pairs, (req, expected) in [("priming", warmups, priming), ("timed", repeats, timed)]:
        if req.get("embedding") != "local/potion-retrieval-32m" or req.get("allow_remote_history") is not False:
            raise ValueError("This benchmark requires the frozen local Potion request")
        request_bytes = json.dumps(req, ensure_ascii=False).encode()
        save(trace_dir / (phase + "-request.json"), req)
        for pair in range(pairs):
            order = ("sqlite", "zvec") if pair % 2 == 0 else ("zvec", "sqlite")
            for version in order:
                command = [str(bins[version]), "--history", "search", "--mode", "direct", "--root", str(roots[version])]
                prefix = trace_dir / f"{phase}-{pair:03d}-{version}"
                start = time.perf_counter_ns()
                try:
                    proc = subprocess.run(command, input=request_bytes, capture_output=True,
                                          env=env, timeout=args.timeout, check=False)
                except subprocess.TimeoutExpired as exc:
                    prefix.with_suffix(".stderr").write_bytes(exc.stderr or b"")
                    prefix.with_suffix(".stdout").write_bytes(exc.stdout or b"")
                    raise
                latency_ms = (time.perf_counter_ns() - start) / 1_000_000
                prefix.with_suffix(".stderr").write_bytes(proc.stderr)
                with gzip.open(prefix.with_suffix(".json.gz"), "wb") as fh:
                    fh.write(proc.stdout)
                row = {"phase": phase, "pair": pair, "sequence": len(rows), "backend": version,
                       "ms": latency_ms, "returncode": proc.returncode}
                rows.append(row)
                save(out / "cli-samples.json", rows)
                if proc.returncode:
                    raise RuntimeError(f"{version} failed, see {prefix}.stderr")
                actual = json.loads(proc.stdout)
                checked = ("snapshot", "indexed_through", "hits", "context", "candidates", "returned_bytes")
                for field in checked:
                    if actual[field] != expected[field]:
                        raise ValueError(f"{prefix.name}: frozen {field} differs")
                cache = actual["vector"]
                for field in ("profile", "cached_parts", "visible_parts", "embedded_parts"):
                    if cache[field] != expected["vector"][field]:
                        raise ValueError(f"{prefix.name}: frozen vector {field} differs")
                if cache["embedded_parts"] != 0:
                    raise ValueError(f"{prefix.name}: document embedding cache was cold")
                row.update(hits=len(actual["hits"]), cached_parts=cache["cached_parts"], validated=True)
                save(out / "cli-samples.json", rows)
    filtered = [r for r in rows if r["phase"] == "timed"]
    times = {name: [r["ms"] for r in filtered if r["backend"] == name] for name in bins}
    result = {name: samples(v) for name, v in times.items()}
    result["paired_zvec_minus_sqlite"] = samples([b-a for a, b in zip(times["sqlite"], times["zvec"])])
    save(out / "cli-summary.json", result)
    for name, values in result.items():
        print(f"{name:>24}: median {values['median_ms']:.3f} ms, n={values['n']}")


def run_native(args, roots, out, work, query_path):
    command = [str(args.native_bin), "--sqlite", str(roots["sqlite"] / ".zvec-grep/history/events.sqlite"),
               "--zvec", str(roots["zvec"] / ".zvec-grep/history/events.zvec"),
               "--request", str(query_path), "--out", str(out / "native.json"),
               "--warmup", str(args.native_warmup), "--repeats", str(args.native_repeats)]
    save(out / "native-command.json", command)
    proc = subprocess.run(command, capture_output=True, env=local_env(work, args.model_cache), check=False)
    (out / "native.stdout").write_bytes(proc.stdout)
    (out / "native.stderr").write_bytes(proc.stderr)
    if proc.returncode:
        raise RuntimeError(f"Native benchmark failed. See {out / 'native.stderr'}")
    stats = read_json(out / "native.json")["statistics"]
    print("Native medians in milliseconds (9 event/revision keys)")
    print(f"{'backend':>12} {'held query':>12} {'open':>12} {'open+query+close':>18}")
    for name, phases in stats.items():
        query = phases["held"]["query_us"]["median"] / 1000
        opened = phases["reopen"]["open_us"]["median"] / 1000
        total = phases["reopen"]["total_us"]["median"] / 1000
        print(f"{name:>12} {query:12.3f} {opened:12.3f} {total:18.3f}")
    print(f"Native scalar timings: {out / 'native.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent,
                        help="Extracted bundle containing fixture/ and runtime/ (default: next to this script)")
    parser.add_argument("--mode", choices=["all", "cli", "native"],
                        help="Default: all in a full bundle, native in a scalar-only bundle")
    parser.add_argument("--output", type=Path, help="New directory for traces and timings. Default: a fresh directory in cwd")
    parser.add_argument("--repeats", type=int, default=12, help="Measured pairs of fresh CLI processes")
    parser.add_argument("--warmup", type=int, default=2, help="Filtered CLI priming pairs (retained, excluded from median)")
    parser.add_argument("--historical", action="store_true",
                        help="Original CLI schedule: 3 unfiltered pairs then 3 filtered pairs; overrides CLI repeat/warmup counts")
    parser.add_argument("--native-repeats", type=int, default=50)
    parser.add_argument("--native-warmup", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per CLI request")
    parser.add_argument("--sqlite-cli", type=Path)
    parser.add_argument("--zvec-cli", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--native-bin", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.native_repeats, args.timeout) < 1 or min(args.warmup, args.native_warmup) < 0:
        parser.error("repeats and timeout must be positive; warmup must be nonnegative")
    bundle = args.bundle.resolve()
    fixture = bundle / "fixture"
    runtime = bundle / "runtime"
    if args.mode is None:
        args.mode = "all" if (runtime / "sqlite/zg").is_file() or args.sqlite_cli else "native"
    args.model_cache = (args.model_cache or runtime / "models").resolve()
    args.native_bin = (args.native_bin or runtime / "native/filter-scalar-bench").resolve()
    bins = {"sqlite": (args.sqlite_cli or runtime / "sqlite/zg").resolve(),
            "zvec": (args.zvec_cli or runtime / "zvec/zg").resolve()}
    manifest = read_json(fixture / "manifest.json")
    for relative, expected in manifest["files"].items():
        path = bundle / relative
        if args.mode == "native" and relative.startswith(("runtime/sqlite/", "runtime/zvec/", "runtime/models/", "runtime/profile/")):
            continue
        if digest(path) != expected:
            raise ValueError(f"Fixture or runtime checksum mismatch: {relative}")
    out = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="filter-perf-", dir=Path.cwd()))
    if out.is_relative_to(fixture) or out.is_relative_to(runtime):
        parser.error("choose an output directory outside fixture/ and runtime/")
    if args.output:
        out.mkdir(parents=True, exist_ok=False)
    run_record = {"status":"running", "command": sys.argv, "platform": platform.platform(),
                  "machine": platform.machine(), "python": platform.python_version(), "mode": args.mode,
                  "fixture_manifest_sha256": digest(fixture / "manifest.json"),
                  "clock": time.get_clock_info("perf_counter").implementation,
                  "historical_cli_schedule": args.historical, "argv_paths": {}}
    for name, path in {**(bins if args.mode != "native" else {}),
                       **({"native": args.native_bin} if args.mode != "cli" else {})}.items():
        run_record["argv_paths"][name] = {"path": str(path), "sha256": digest(path)}
    save(out / "run.json", run_record)
    try:
        # Timed zg invocations may update collection bookkeeping even for a search.
        # Never run them against the data shipped in the bundle.
        with tempfile.TemporaryDirectory(prefix="filter-perf-work-") as tmp:
            work = Path(tmp)
            roots = {name: work / name for name in bins}
            for name, dest in roots.items():
                shutil.copytree(fixture / name, dest)
            if args.mode in ("cli", "all"):
                # The model loader can refresh its verification stamp after a move.
                model_copy = work / "model-cache"
                shutil.copytree(args.model_cache, model_copy)
                args.model_cache = model_copy
                paired_run(bins, roots, args, out, work, fixture)
            if args.mode in ("native", "all"):
                run_native(args, roots, out, work, fixture / "query.json")
    except Exception as exc:
        run_record.update(status="failed", error=str(exc))
        save(out / "run.json", run_record)
        raise
    run_record["status"] = "complete"
    save(out / "run.json", run_record)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
