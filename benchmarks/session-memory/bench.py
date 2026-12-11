"""Pinned OmniMemEval bridge. Only the explicit 'answer' phase calls LLMs."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from cachly_replay import RELEASES, prepare_archive, validate_archive
from session_client import EMBEDDING
import history_import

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
QWEN_PATCH = HERE / "qwen.patch"
SESSION_PATCH = HERE / "locomo-session.patch"
CLIENT = HERE / "session_client.py"
TOP_K = 20
EXPECTED = {"lme": 500, "locomo": 1540}
PROTOCOL = ("omni", "patch_sha256", "qwen_sha256", "session_patch_sha256", "adapter_sha256", "data_sha256", "top_k")


def git(*args):
    return subprocess.check_output(["git", "-C", OMNI, *args], text=True).strip()


def check_harness():
    if not (OMNI / ".git").is_dir() or git("rev-parse", "HEAD") != REVISION:
        raise SystemExit("Missing or incompatible OmniMemEval checkout. Run bench.py prepare.")
    for patch in (PATCH, QWEN_PATCH, SESSION_PATCH):
        git("apply", "--reverse", "--check", str(patch))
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
    # Allow the original bridge to be upgraded without resetting its checkout.
    for patch in (PATCH, QWEN_PATCH, SESSION_PATCH):
        if subprocess.run(["git", "-C", OMNI, "apply", "--check", str(patch)],
                          stderr=subprocess.DEVNULL).returncode == 0:
            git("apply", str(patch))
        git("apply", "--reverse", "--check", str(patch))
    shutil.copyfile(CLIENT, OMNI / "scripts/client_factory/session_client.py")
    print(f"Prepared {OMNI} at {REVISION}. No dataset or model downloaded.")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def protocol(source):
    return dict(omni=REVISION, patch_sha256=digest(PATCH), qwen_sha256=digest(QWEN_PATCH),
                session_patch_sha256=digest(SESSION_PATCH),
                data_sha256=digest(source), adapter_sha256=digest(CLIENT), top_k=TOP_K)


def replay(suite, version=None):
    """Validate a release. Only a versioned import creates retrieval results."""
    check_harness()
    source = OMNI / DATA[suite]
    if not source.is_file():
        raise SystemExit(f"Prepare {source} first (see README).")
    archive = prepare_archive(suite, ARTIFACTS / "cachly")
    payload = validate_archive(suite, archive, source)
    print(f"Verified {EXPECTED[suite]} historical cachly contexts for {suite}.")
    if version is None:
        return
    out = OMNI / "results" / suite / f"cachly-{version}"
    if out.exists():
        raise SystemExit(f"Results already exist at {out}. Pick a fresh version.")
    out.mkdir(parents=True)
    search = out / f"cachly_{suite}_search_results.json"
    search.write_bytes(payload)
    url, sha = RELEASES[suite]
    meta = dict(protocol(source), retrieval="replay", release=url, release_sha256=sha,
                search_sha256=digest(search))
    (out / "retrieve.json").write_text(json.dumps(meta, indent=2))
    (out / ".step_2_done").touch()
    print(f"Imported search records only into {out}. No API calls.")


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
    env.setdefault("TIKTOKEN_CACHE_DIR", str(ARTIFACTS / "tiktoken"))
    # The upstream shell scripts use 'python' for their subprocesses.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    cmd = command(args.phase, args.suite, args.backend, args.version, env_file)
    metadata = dict(protocol(source), command=cmd, retrieval="live")
    if args.phase == "retrieve":
        if out.exists():
            raise SystemExit(f"Results already exist at {out}. Pick a fresh version.")
        if args.backend == "zg":
            binary = args.zg.resolve()
            if not os.access(binary, os.X_OK) or not binary.is_file():
                raise SystemExit(f"Build the native Rust CLI or supply --zg. Missing {binary}")
            env["ZG_BIN"] = str(binary)
            metadata.update(zg=str(binary), zg_sha256=digest(binary), embedding=EMBEDDING,
                            granularity="session" if args.suite == "locomo" else "message")
        out.mkdir(parents=True)
    else:
        if not (out / ".step_2_done").is_file():
            raise SystemExit(f"Complete retrieval first for {out}.")
        previous = json.loads((out / "retrieve.json").read_text())
        if any(previous.get(k) != metadata[k] for k in PROTOCOL):
            raise SystemExit("Retrieval inputs changed. Use a fresh version.")
        metadata["retrieval"] = previous["retrieval"]
        if previous["retrieval"] == "replay":
            search = out / f"cachly_{args.suite}_search_results.json"
            if not search.is_file() or digest(search) != previous["search_sha256"]:
                raise SystemExit("Replay data changed. Import a fresh version.")
        if args.backend == history_import.BACKEND:
            search = out / f"{args.backend}_{args.suite}_search_results.json"
            if (previous.get("retrieval") != "history-import" or not search.is_file()
                    or digest(search) != previous.get("search_sha256")
                    or digest(Path(history_import.__file__)) != previous.get("importer_sha256")):
                raise SystemExit("History import changed. Import a fresh version.")
            metadata.update({key:previous[key] for key in ("delivery","reserve","vector_projection","search_sha256")})
        for stage in ("ANSWER", "EVAL"):
            if config[f"{stage}_BASE_URL"].startswith("https://.cn-beijing."):
                raise SystemExit("Missing DASHSCOPE_WORKSPACE_ID in the Qwen configuration.")
            if config[f"{stage}_MODEL"] == "qwen3.7-max-preview":
                raise SystemExit("Use qwen3.7-max. The preview requires thinking mode.")
        metadata.update(answer_model=config["ANSWER_MODEL"], judge_model=config["EVAL_MODEL"])
        if (out / "answer.json").exists():
            raise SystemExit("Answer phase already attempted. Use a fresh version.")
    # A fresh manifest for each phase prevents unintentional paid reruns.
    with (out / f"{args.phase}.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    view = history_import.answer_harness(OMNI) if args.backend == history_import.BACKEND else nullcontext(OMNI)
    with view as cwd:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    if args.phase == "answer":
        # OmniMemEval removes all its step markers on successful completion.
        (out / ".answer_complete").touch()
    print(f"Results: {out}")


def compare(suite, version, include_cachly, include_history=False):
    """Read saved scores only. Reject incomplete runs and protocol mismatches."""
    rows = []
    reference = None
    backends = ["recent", "zg"]
    if include_cachly:
        backends.append("cachly")
    if include_history:
        backends.append(history_import.BACKEND)
    for backend in backends:
        out = OMNI / "results" / suite / f"{backend}-{version}"
        if not (out / ".answer_complete").is_file():
            raise SystemExit(f"Incomplete run: {out}")
        config = json.loads((out / "answer.json").read_text())
        # Archived runs predate the separate LoCoMo transcript patch.
        config.setdefault("session_patch_sha256", None)
        signature = [config[k] for k in (*PROTOCOL, "answer_model", "judge_model")]
        if reference is not None and signature != reference:
            raise SystemExit(f"Incompatible evaluation settings: {out}")
        reference = signature
        grades = json.loads((out / f"{backend}_{suite}_grades.json").read_text())
        count = sum(group["total"] for group in grades["category_scores"].values())
        if count != EXPECTED[suite]:
            raise SystemExit(f"Incomplete coverage: {count}/{EXPECTED[suite]} in {out}")
        metrics = grades["metrics"]
        usage = json.loads((out / "token_usage_answer.json").read_text())["modules"]["ANSWER"]
        if usage["call_count"] != count:
            raise SystemExit(f"Incomplete answer usage: {out}")
        label = "cachly-replay" if config["retrieval"] == "replay" else backend
        rows.append(f"{label}\t{count}\t{metrics['llm_judge_score']:.2%}\t"
                    f"{metrics['context_tokens']:.1f}\t{usage['prompt_tokens'] / count:.1f}")
    print("backend\tquestions\taccuracy\tmean_raw_context_tokens\tmean_answer_prompt_tokens")
    print("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    setup = commands.add_parser("prepare", help="Fetch the pinned harness and install the clients")
    setup.add_argument("--replay", action="store_true", help="Cache and validate both releases against prepared data")
    load = commands.add_parser("replay", help="Use official cachly retrieval only, without a service or key")
    load.add_argument("suite", choices=DATA)
    load.add_argument("--version", required=True)
    history = commands.add_parser("import-history", help="Offline step-2 import of verified full native results")
    history.add_argument("suite", choices=DATA)
    history.add_argument("--version", required=True)
    history.add_argument("--run", required=True, type=Path)
    history.add_argument("--reserve", required=True, type=int)
    history.add_argument("--delivery", required=True, choices=("search","context"))
    history.add_argument("--context-run", type=Path)
    summary = commands.add_parser("compare", help="Compare saved results without model calls")
    summary.add_argument("suite", choices=DATA)
    summary.add_argument("--version", required=True)
    summary.add_argument("--cachly", action="store_true", help="Include the optional third arm")
    summary.add_argument("--history", action="store_true", help="Include an imported native zg-history arm")
    for phase in ("retrieve", "answer"):
        sub = commands.add_parser(phase, help="Steps 1–2" if phase == "retrieve"
                                  else "Steps 3–6, consumes answer and judge API quota")
        sub.add_argument("suite", choices=DATA)
        backends = ("recent", "zg", "cachly")
        sub.add_argument("backend", choices=backends+(history_import.BACKEND,) if phase=="answer" else backends)
        sub.add_argument("--version", required=True)
        sub.add_argument("--env", type=Path, default=HERE / ".env")
        if phase == "retrieve":
            sub.add_argument("--zg", type=Path, default=HERE.parents[1] / "rust/target/release/zg")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
        if args.replay:
            for suite in DATA:
                replay(suite)
    elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.version):
        parser.error("Use a simple alphanumeric version with optional hyphens or underscores.")
    elif args.phase == "import-history":
        try:
            history_import.import_run(args, sys.modules[__name__])
        except ValueError as exc:
            parser.error(str(exc))
    elif args.phase == "compare":
        compare(args.suite, args.version, args.cachly, args.history)
    elif args.phase == "replay":
        replay(args.suite, args.version)
    else:
        run(args)


if __name__ == "__main__":
    main()
