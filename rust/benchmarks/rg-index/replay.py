"""Replay native OCR whole-tree literal queries against Git and three zg cache states."""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import tempfile
import time
from itertools import groupby
from pathlib import Path

FIXTURE = Path(__file__).with_name("queries.json")
SOURCES = {"no-index": "git", "base-only": "delta", "head-index": "index"}
MODES = ["git", *SOURCES]


def execute(cmd, root, env, *, grep=False):
    start = time.perf_counter_ns()
    run = subprocess.run(cmd, cwd=root, env=env, capture_output=True,
                         stdin=subprocess.DEVNULL, timeout=300)
    ms = (time.perf_counter_ns() - start) / 1_000_000
    if run.returncode != 0 and not (grep and run.returncode == 1 and not run.stdout and not run.stderr):
        raise RuntimeError(f"{cmd} failed ({run.returncode}): {run.stderr.decode(errors='replace')[:1000]}")
    return round(ms, 3), run.stdout, run.stderr


def git_hits(data, sha):
    for row in data.split(b"\n"):
        if row:
            rev, path, line, text = row.split(b":", 3)
            if rev != sha.encode():
                raise ValueError(f"Unexpected Git revision {rev!r}")
            yield path, int(line), text


def zg_hits(data):
    if data == b"No matches.\n":
        return
    if not data:
        raise ValueError("Empty zg response")
    path = None
    for row in data.split(b"\n"):
        if not row:
            path = None
        elif path is None:
            path = row.removeprefix(b"./")
        else:
            match = re.fullmatch(rb"  (\d+): (.*)", row)
            if match is None:
                raise ValueError(f"Unexpected zg output for {path!r}")
            yield path, int(match[1]), match[2]


def ocr_hash(hits):
    """Reproduce the visible OCR 1.14.6 reply, including the global limit and file count."""
    result = bytearray()
    if not hits:
        result.extend(b"No matches found")
    if len(hits) > 100:
        count = len({path for path, _, _ in hits})
        result.extend(f"Note: Showing the first 100 matches across {count} matching files. "
                      "Some files are partially shown or omitted entirely. "
                      "Narrow file_patterns to see the rest.\n".encode())
    for path, rows in groupby(hits[:100], key=lambda h: h[0]):
        rows = list(rows)
        result.extend(b"File: %s\nMatch lines: %d\n" % (path, len(rows)))
        for _, line, text in rows:
            result.extend(b"%d|%s\n" % (line, text))
        result.extend(b"\n")
    return hashlib.sha256(result.decode(errors="replace").encode()).hexdigest()


def compare(want, got):
    if want == got:
        return "exact"
    if [r[:2] for r in want] != [r[:2] for r in got]:
        return "location-or-order"
    if all(a[2].decode().rstrip() == b[2].decode() for a, b in zip(want, got)):
        return "trim-end"
    return "content"


def commands(zg, sha, query):
    text = query["text"]
    sensitive = query["case_sensitive"]
    git = ["git", "--no-pager", "-c", "core.quotepath=false", "grep", "-I"]
    if not sensitive:
        git.append("-i")
    git.extend(["-F", "-n", "--no-color", "--max-count", "101", "-e", text, sha, "--"])
    search = [zg, "--rg", "--rev", sha, "-F", "-s" if sensitive else "-i", "-m", "101", "-e", text]
    return {"git": git, **dict.fromkeys(SOURCES, search)}


def inventory(home):
    return {p.relative_to(home): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in home.rglob("*") if p.is_file()}


def repository(args, case):
    if args.repos:
        return (args.repos / case["repo"]).resolve()
    source = json.loads((args.round20 / "sources" / (case["id"] + ".json")).read_bytes())
    for key in ("head", "merge_base"):
        if source[key] != case[key]:
            raise ValueError(f"Wrong {key} in case {case['id']}")
    return Path(source["path"]).resolve()


def replay(args, case, work, emit):
    root = repository(args, case)
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    base_env = dict(inherited, HOME=str(work), LC_ALL="C.UTF-8", NO_COLOR="1",
                    GIT_NO_REPLACE_OBJECTS="1",
                    GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                    GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    base_env.pop("RUST_LOG", None)
    env = {"git": base_env}
    initial = {}
    for mode in SOURCES:
        home = work / mode
        home.mkdir()
        env[mode] = dict(base_env, ZVEC_GREP_HOME=str(home))
        if mode != "no-index":
            rev = case["head" if mode == "head-index" else "merge_base"]
            ms, _, _ = execute([args.zg, "--index", "--rg", "--rev", rev], root, env[mode])
            initial[mode] = inventory(home)
            size = sum(length for length, _ in initial[mode].values())
            if not size:
                raise RuntimeError(f"No index files in {home}")
            emit("build", mode=mode, revision=rev, ms=ms, bytes=size)
        else:
            initial[mode] = {}
    groups = {"ordinary": [], "timeout": []}
    failed = False
    for query in case["queries"]:
        group = "timeout" if query["kind"] == "timeout" else "ordinary"
        if group == "timeout" and not args.include_slow:
            continue
        cmd = commands(args.zg, case["head"], query)
        order = MODES.copy()
        random.Random(int(case["id"]) * 10000 + query["line"]).shuffle(order)
        trials = []
        for rep in range(args.repeats):
            times, hits = {}, {}
            for mode in order:
                times[mode], data, _ = execute(cmd[mode], root, env[mode], grep=mode == "git")
                hits[mode] = list(git_hits(data, case["head"]) if mode == "git" else zg_hits(data))
            parity = {mode: compare(hits["git"], hits[mode]) for mode in SOURCES}
            counts = {mode: len(hits[mode]) for mode in MODES}
            ocr = {}
            if group == "ordinary":
                ocr = {mode: ocr_hash(hits[mode]) == query["ocr_sha256"] for mode in MODES}
            failed |= any(p != "exact" for p in parity.values()) or not all(ocr.values())
            emit("query", run=query["run"], line=query["line"], kind=query["kind"], rep=rep + 1,
                 ms=times, hits=counts, parity=parity, matches_trace=ocr)
            trials.append(times)
            order = order[1:] + order[:1]
        medians = {m: statistics.median(t[m] for t in trials) for m in MODES}
        groups[group].append(medians)
        print(f"{query['run']}:{query['line']}", medians, parity, flush=True)

    # Check actual routing after timing so a fallback cannot masquerade as a cache hit.
    probe = commands(args.zg, case["head"], case["queries"][0])
    for mode, source in SOURCES.items():
        _, _, logs = execute(probe[mode], root, dict(env[mode], RUST_LOG="debug"))
        event = next((s for s in logs.splitlines() if b"rg revision source" in s), b"")
        if not re.search(rb'\bsource="?' + source.encode() + rb'\b', event):
            raise RuntimeError(f"Expected {mode} to use {source}, got {event!r}")
        if inventory(work / mode) != initial[mode]:
            raise RuntimeError(f"Query changed the {mode} cache")
        emit("route", mode=mode, source=source)
    # Only after all timed base-only probes, persist B and check that A and B
    # both serve indexed searches. Account for tables as well as blob bytes.
    home = work / "base-only"
    before = sum(length for length, _ in initial["base-only"].values())
    ms, summary, _ = execute([args.zg, "--index", "--rg", "--rev", case["head"]],
                             root, env["base-only"])
    after = sum(length for length, _ in inventory(home).values())
    for revision in (case["merge_base"], case["head"]):
        check = commands(args.zg, revision, case["queries"][0])["base-only"]
        _, _, logs = execute(check, root, dict(env["base-only"], RUST_LOG="debug"))
        if not any(b"rg revision source" in s and b'source="index"' in s
                   for s in logs.splitlines()):
            raise RuntimeError(f"Expected persisted index for {revision}")
    emit("incremental-build", ms=ms, extra_bytes=after-before, bytes=after,
         summary=summary.decode().strip())
    return groups, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pool = parser.add_mutually_exclusive_group(required=True)
    pool.add_argument("--round20", type=Path, help="Round 20 directory with sources/<id>.json")
    pool.add_argument("--repos", type=Path, help="Root containing local <owner>/<repo> Git repositories")
    parser.add_argument("--zg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", action="append", help="Limit to one numeric case ID, repeatable")
    parser.add_argument("--include-slow", action="store_true")
    args = parser.parse_args()
    args.zg = str(args.zg.resolve(strict=True))
    fixture = json.loads(FIXTURE.read_bytes())
    if args.repeats < 1 or set(args.case or []) - {c["id"] for c in fixture["cases"]}:
        parser.error("Expected a positive repeat count and known case IDs")
    failed = False
    all_times = {"ordinary": [], "timeout": []}
    with args.output.open("x", encoding="utf-8") as out:
        def write(**fields):
            print(json.dumps(fields), file=out, flush=True)

        write(type="run", repeats=args.repeats, include_slow=args.include_slow, cases=args.case,
              git=subprocess.check_output(["git", "--version"], text=True).strip(),
              zg_sha256=hashlib.sha256(Path(args.zg).read_bytes()).hexdigest(),
              fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
        for case in fixture["cases"]:
            if args.case and case["id"] not in args.case:
                continue
            with tempfile.TemporaryDirectory(prefix="zg-rg-bench-") as temp:
                def emit(kind_name, **fields):
                    write(type=kind_name, case=case["id"], **fields)

                groups, mismatch = replay(args, case, Path(temp).resolve(), emit)
                failed |= mismatch
                for key, values in groups.items():
                    all_times[key].extend(values)
        for key, rows in all_times.items():
            if rows:
                ms = {m: statistics.median(r[m] for r in rows) for m in MODES}
                print(key, len(rows), "median ms", ms)
                write(type="summary", group=key, queries=len(rows), median_ms=ms)
    if failed:
        raise SystemExit("Result mismatch: inspect parity and matches_trace in the JSONL file")


if __name__ == "__main__":
    main()
