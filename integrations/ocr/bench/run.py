"""Run fixed-group R22-compatible OCR. Only the live subcommand contacts DashScope."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
import threading
import time
import traceback

import review
from snapshots import (HERE, ROOT, BASE, PLAN, CASES, GiB, sha, git, check, configure, prepare,
                       validate_source)

ARMS = ("native", "v3", "aligned")
SMALL = "gofr-dev__gofr@49ab394"
PRINT = threading.Lock()


def emit(*args):
    with PRINT:
        print(*args, flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["list", "check", "smoke", "live"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--case", action="append", help="Repeat for multiple case IDs")
    g.add_argument("--all", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--jobs", type=int, default=1, choices=range(1, 13))
    p.add_argument("--clients", type=Path, default=BASE / "clients")
    p.add_argument("--bin", type=Path, help="Folder holding zg and zg-components")
    p.add_argument("--sources", type=Path, default=BASE / "sources")
    p.add_argument("--out", type=Path, help="Private output root. Keep separate for each experiment.")
    p.add_argument("--reserve-gib", type=int, default=10)
    a = p.parse_args()
    if a.mode == "live" and not (a.case or a.all):
        p.error("Explicitly select --case ID or --all for paid reviews")
    if len(set(a.arms)) != len(a.arms) or a.reserve_gib < 1:
        p.error("Use distinct arms and a positive disk reserve")
    if a.case and set(a.case) - CASES.keys():
        p.error("Unknown case, run list first")
    a.ids = set(a.case or ([SMALL] if a.mode == "smoke" and not a.all else CASES))
    a.repo = ROOT
    a.public = a.repo / "integrations/ocr"
    a.bin = (a.bin or a.repo / "rust/target/release").resolve()
    a.clients = a.clients.resolve()
    a.sources = a.sources.resolve()
    a.out = (a.out or BASE / ("run-" + a.mode)).resolve()
    return a


def tasks(a):
    for n, (key, (first, _)) in enumerate(PLAN["cases"].items()):
        if key not in a.ids:
            continue
        arms = [first, "aligned" if first == "v3" else "v3"]
        arms.insert(n % 3, "native")
        for arm in arms:
            if arm in a.arms:
                yield key, arm


def linked_clients(a):
    pin = json.loads((a.public / "client/frozen.json").read_bytes())
    built = json.loads((a.clients / "manifest.json").read_bytes())
    check(built["commit"] == pin["commit"] == PLAN["ocr_commit"], "Incorrect OCR commit")
    for label in ("native", "zg"):
        rec = built["clients"][label]
        check(rec["tool"] == pin["clients"][label]["tool"] and
              rec["overlay"] == pin["clients"][label]["overlay"] and
              rec["binary"] == sha(a.clients / ("ocr-" + label)), "Wrong OCR clients")
    return built["clients"]


def freeze(a):
    info = dict(mode=a.mode, index="rebuild",
                repo=git(a.repo, "rev-parse", "HEAD").decode().strip(),
                clients=linked_clients(a), cohort=sha(HERE / "cohort.json"),
                provider=review.provider()[0] if a.mode == "live" else None)
    paths = list((a.public / "adapter").glob("*.py")) + [a.public / "prepare_pair.py",
                                                         a.public / "snapshots.json"]
    info["adapter"] = {p.name: sha(p) for p in paths}
    info["kit"] = {str(p.relative_to(HERE)): sha(p) for p in HERE.rglob("*")
                   if p.is_file() and p.suffix in (".py", ".json", ".jsonl")}
    info["backend"] = {p.name: sha(p) for p in sorted(a.bin.iterdir()) if p.is_file()
                       and (p.name in ("zg", "zg-components") or ".so" in p.name or ".dylib" in p.name)
                       } if a.bin.is_dir() else {}
    if any(x != "native" for x in a.arms):
        check({"zg", "zg-components"} <= info["backend"].keys(), "Missing Rust binaries")
    path = a.out / "settings.json"
    if path.exists():
        check(json.loads(path.read_bytes()) == info, "Run configuration changed. Choose a fresh --out.")
    else:
        check(not any(p.name != ".lock" for p in a.out.iterdir()), "Output folder is not empty")
        path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


def validate_result(key, folder, live, arm):
    record = json.loads((folder / "command.json").read_bytes())
    status = json.loads((folder / "controlled.json").read_bytes())
    result = json.loads((folder / "review.json").read_bytes())
    check(record["live"] == live and record["case"] == key and status["live"] == live
          and record["search"] == ("git-grep" if arm == "native" else "gateway")
          and status["starts"] == review.CASES[key]["starts"]
          and result["groups"] == review.CASES[key]["groups"] and result["status"] == "complete",
          "Saved review has drifted")
    marker = json.loads((folder / "finished-review.json").read_bytes())
    check(marker == dict(arm=arm, case=key, digest=sha(folder / "review.json")), "Corrupt review")


def evaluate(a, key, arm, stage):
    from adapter.run import bridge
    row = CASES[key]
    live = a.mode == "live"
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=a.out / ".work") as work:
        pair = Path(work)
        src = prepare(a.sources, key, arm, pair, a.bin / "zg")
        channel = nullcontext(None)
        binary = a.clients / "ocr-native"
        if arm != "native":
            binary = a.clients / "ocr-zg"
            channel = bridge(backend=arm, case=key, pair=pair, head=row["head"],
                             merge_base=row["merge_base"], zg=a.bin / "zg", worker=a.bin / "zg-components",
                             log=stage / "search-calls.jsonl")
        with channel as env:
            result = review.run_review(case_id=key, repo=src, ocr=binary, out=stage, search_env=env, live=live)
        if arm != "native":
            events = [json.loads(line) for line in (stage / "search-calls.jsonl").read_text().splitlines()]
            for event in events:
                if event["status"] == 200:
                    expected = row[{"new": "head", "old": "merge_base"}[event["side"]]]
                    check(event["id"] == key and event["revision"] == expected, "Wrong backend revision")
            if not live:
                check({x["side"] for x in events if x["status"] == 200} == {"old", "new"},
                      "Missing offline search on one side")
        marker = dict(arm=arm, case=key, digest=sha(stage / "review.json"))
        (stage / "finished-review.json").write_text(json.dumps(marker))
        emit("review", key, arm, "groups", len(result["groups"]), "code_search",
             result["tool_calls"]["by_tool"].get("code_search", 0))


def job(a, key, arm):
    live = a.mode == "live"
    folder = a.out / key / arm
    stage = a.out / ".attempts" / (key + "-" + arm)
    try:
        if not folder.exists():
            folder.parent.mkdir(exist_ok=True)
            if stage.exists() and not (stage / "finished-review.json").exists():
                if (stage / "review.json").exists():
                    raise RuntimeError("Review exists without verified marker. Inspect this attempt first.")
                stage.rename(stage.with_name(stage.name + "-" + str(time.time_ns())))
            if not stage.exists():
                stage.mkdir()
                emit("start", key, arm)
                evaluate(a, key, arm, stage)
            validate_result(key, stage, live, arm)
            stage.rename(folder)
        else:
            validate_result(key, folder, live, arm)
            emit("reuse review", key, arm)
        cmd = [sys.executable, "-B", HERE / "judge/score.py", "--case", key, "--run", folder]
        if live:
            cmd.append("--live")
        with (folder / "score.log").open("ab") as log:
            sp.run(cmd, check=True, stdout=log, stderr=sp.STDOUT)
        if live:
            check((folder / "judge.json").exists(), "Missing score")
        return True
    except Exception:
        path = a.out / ".errors" / f"{key}-{arm}-{time.time_ns()}.txt"
        path.write_text(traceback.format_exc())
        emit("FAILED", key, arm, "see", path)
        return False


def run(a):
    freeze(a)
    for name in (".attempts", ".errors", ".work"):
        (a.out / name).mkdir(exist_ok=True)
    pending = list(tasks(a))
    active, failures = {}, []
    total = len(pending)
    emit("jobs", total, "mode", a.mode, "outer concurrency", a.jobs)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        while pending or active:
            while pending and len(active) < a.jobs and not (a.out / "STOP").exists():
                key, arm = pending[0]
                estimate = PLAN["cases"][key][1] + GiB
                if (a.out / key / arm / "review.json").exists():
                    estimate = 0
                available = shutil.disk_usage(a.out).free - a.reserve_gib * GiB
                if available < estimate + sum(r[2] for r in active.values()):
                    if active:
                        break
                    raise RuntimeError(f"Insufficient disk space for {key}. Resume after freeing space.")
                pending.pop(0)
                active[pool.submit(job, a, key, arm)] = (key, arm, estimate)
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                key, arm, _ = active.pop(future)
                if not future.result():
                    failures.append([key, arm])
                emit("finished", total - len(pending) - len(active), "/", total, "failures", len(failures))
    if a.mode == "live":
        cmd = [sys.executable, "-B", HERE / "judge/summary.py", "--root", a.out, "--arms", *a.arms]
        for key in sorted(a.ids):
            cmd.extend(["--case", key])
        with (a.out / "summary.json").open("wb") as out:
            sp.run(cmd, stdout=out, check=True)
    (a.out / "progress.json").write_text(json.dumps(dict(total=total, failed=failures, pending=pending), indent=2))
    return int(bool(failures or pending))


def main():
    a = arguments()
    if a.mode == "list":
        for key in sorted(a.ids):
            print(key, CASES[key]["pr"])
        return 0
    os.umask(0o077)
    check(not a.out.is_relative_to(a.sources) and
          (not a.out.is_relative_to(ROOT) or a.out.is_relative_to(ROOT / ".cache")),
          "Keep private output in .cache or outside the repository")
    configure(review.load_cases())
    check(review.SETTINGS == PLAN["settings"], "Review settings differ from R22")
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(a.out), TMP=str(a.out), TEMP=str(a.out))
    tempfile.tempdir = str(a.out)
    sys.path.insert(0, str(a.public))
    sp.run([sys.executable, "-B", HERE / "judge/prepare.py"], check=True)
    if a.mode == "check":
        for key in sorted(a.ids):
            validate_source(a.sources, key)
        print(len(a.ids), "PR source ranges verified")
        return 0
    with (a.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
