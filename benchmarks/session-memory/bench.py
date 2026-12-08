"""Pinned OmniMemEval bridge. Only the explicit 'answer' phase calls LLMs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from session_client import EMBEDDING

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
OMNI = ARTIFACTS / "omni"
UPSTREAM = "https://github.com/MemTensor/OmniMemEval.git"
REVISION = "f231d8c815a165b8be730cc11976e3c9b08710f2"
DATA = {
    "lme": "data/longmemeval/longmemeval_s_cleaned.json",
    "locomo": "data/locomo/locomo10.json",
}
PATCH = HERE / "omni.patch"
CLIENT = HERE / "session_client.py"
TOP_K = 20
EXPECTED = {"lme": 500, "locomo": 1540}
PROTOCOL = ("omni", "patch_sha256", "adapter_sha256", "data_sha256", "top_k")


def git(*args):
    return subprocess.check_output(["git", "-C", OMNI, *args], text=True).strip()


def check_harness():
    if not (OMNI / ".git").is_dir() or git("rev-parse", "HEAD") != REVISION:
        raise SystemExit("Missing or incompatible OmniMemEval checkout. Run bench.py prepare.")
    git("apply", "--reverse", "--check", str(PATCH))
    if (OMNI / "scripts/client_factory/session_client.py").read_bytes() != CLIENT.read_bytes():
        raise SystemExit("Adapter changed. Run bench.py prepare again.")


def prepare():
    """Install in a dedicated ignored checkout. Data download is a separate step."""
    if not OMNI.exists():
        OMNI.mkdir(parents=True)
        git("init", "-q")
    if not (OMNI / ".git").is_dir():
        raise SystemExit(f"Expected a dedicated git checkout in {OMNI}")
    if not (OMNI / "scripts").exists():
        git("fetch", "--depth=1", UPSTREAM, REVISION)
        git("checkout", "-q", "--detach", REVISION)
    if git("rev-parse", "HEAD") != REVISION:
        raise SystemExit(f"Unexpected OmniMemEval revision under {OMNI}")
    if not git("status", "--porcelain", "--untracked-files=no"):
        git("apply", str(PATCH))
    git("apply", "--reverse", "--check", str(PATCH))
    shutil.copyfile(CLIENT, OMNI / "scripts/client_factory/session_client.py")
    print(f"Prepared {OMNI} at {REVISION}. No dataset or model downloaded.")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(phase, suite, backend, version, env_file):
    cmd = ["bash", f"scripts/run_{suite}_eval.sh", "--lib", backend,
           "--version", version, "--env", str(env_file), "--workers", "1",
           "--top-k", str(TOP_K), "--num-runs", "1", "--save-model-input", "1"]
    if suite == "lme":
        cmd += ["--streaming", "1"]
    if phase == "retrieve":
        cmd += ["--to-step", "2"]
    else:
        cmd += ["--from-step", "3", "--to-step", "6"]
    return cmd


def run(args):
    from dotenv import dotenv_values

    check_harness()
    source = OMNI / DATA[args.suite]
    if not source.is_file():
        raise SystemExit(f"Prepare {source} first (see README).")
    env_file = args.env.resolve()
    if not env_file.is_file():
        raise SystemExit(f"Missing {env_file}. Copy .env.example to .env.")
    config = dotenv_values(env_file)
    if any(k.startswith("ZG_") for k in config):
        raise SystemExit("Keep ZG_* settings out of the model .env file.")
    required = []
    if args.phase == "answer":
        required = [f"{stage}_{key}" for stage in ("ANSWER", "EVAL")
                    for key in ("MODEL", "BASE_URL", "API_KEY")]
    elif args.backend == "cachly":
        required = ["CACHLY_AML_URL", "CACHLY_AML_KEY"]
    missing = [k for k in required if not config.get(k)]
    if missing:
        raise SystemExit("Missing .env values: " + ", ".join(missing))

    out = OMNI / "results" / args.suite / f"{args.backend}-{args.version}"
    env = dict(os.environ, ZG_SESSION_DIR=str(out / "local"),
               ZG_BENCH_HOME=str(ARTIFACTS / "zg-home"))
    # The upstream shell scripts use 'python' for their subprocesses.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    cmd = command(args.phase, args.suite, args.backend, args.version, env_file)
    metadata = dict(omni=REVISION, patch_sha256=digest(PATCH), data_sha256=digest(source),
                    adapter_sha256=digest(CLIENT), top_k=TOP_K, command=cmd)
    if args.phase == "retrieve":
        if out.exists():
            raise SystemExit(f"Results already exist at {out}. Pick a fresh version.")
        if args.backend == "zg":
            binary = args.zg.resolve()
            if not os.access(binary, os.X_OK) or not binary.is_file():
                raise SystemExit(f"Build the native Rust CLI or supply --zg. Missing {binary}")
            env["ZG_BIN"] = str(binary)
            metadata.update(zg=str(binary), zg_sha256=digest(binary), embedding=EMBEDDING)
        out.mkdir(parents=True)
    else:
        if not (out / ".step_2_done").is_file():
            raise SystemExit(f"Complete retrieval first for {out}.")
        previous = json.loads((out / "retrieve.json").read_text())
        if any(previous[k] != metadata[k] for k in PROTOCOL):
            raise SystemExit("Retrieval inputs changed. Use a fresh version.")
        metadata.update(answer_model=config["ANSWER_MODEL"], judge_model=config["EVAL_MODEL"])
        if (out / "answer.json").exists():
            raise SystemExit("Answer phase already attempted. Use a fresh version.")
    # A fresh manifest for each phase prevents unintentional paid reruns.
    with (out / f"{args.phase}.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    subprocess.run(cmd, cwd=OMNI, env=env, check=True)
    print(f"Results: {out}")


def compare(suite, version, include_cachly):
    """Read saved scores only. Reject incomplete runs and protocol mismatches."""
    rows = []
    reference = None
    for backend in (["recent", "zg", "cachly"] if include_cachly else ["recent", "zg"]):
        out = OMNI / "results" / suite / f"{backend}-{version}"
        if not (out / ".step_6_done").is_file():
            raise SystemExit(f"Incomplete run: {out}")
        config = json.loads((out / "answer.json").read_text())
        signature = [config[k] for k in (*PROTOCOL, "answer_model", "judge_model")]
        if reference is not None and signature != reference:
            raise SystemExit(f"Incompatible evaluation settings: {out}")
        reference = signature
        grades = json.loads((out / f"{backend}_{suite}_grades.json").read_text())
        count = sum(group["total"] for group in grades["category_scores"].values())
        if count != EXPECTED[suite]:
            raise SystemExit(f"Incomplete coverage: {count}/{EXPECTED[suite]} in {out}")
        metrics = grades["metrics"]
        rows.append(f"{backend}\t{count}\t{metrics['llm_judge_score']:.2%}\t{metrics['context_tokens']:.1f}")
    print("backend\tquestions\taccuracy\tmean_context_tokens")
    print("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    commands.add_parser("prepare", help="Fetch the pinned harness and install the clients")
    summary = commands.add_parser("compare", help="Compare saved results without model calls")
    summary.add_argument("suite", choices=DATA)
    summary.add_argument("--version", required=True)
    summary.add_argument("--cachly", action="store_true", help="Include the optional third arm")
    for phase in ("retrieve", "answer"):
        sub = commands.add_parser(phase, help="Steps 1–2" if phase == "retrieve"
                                  else "Steps 3–6, consumes answer and judge API quota")
        sub.add_argument("suite", choices=DATA)
        sub.add_argument("backend", choices=("recent", "zg", "cachly"))
        sub.add_argument("--version", required=True)
        sub.add_argument("--env", type=Path, default=HERE / ".env")
        if phase == "retrieve":
            sub.add_argument("--zg", type=Path, default=HERE.parents[1] / "rust/target/release/zg")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.version):
        parser.error("Use a simple alphanumeric version with optional hyphens or underscores.")
    elif args.phase == "compare":
        compare(args.suite, args.version, args.cachly)
    else:
        run(args)


if __name__ == "__main__":
    main()
