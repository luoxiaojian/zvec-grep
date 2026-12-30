"""Check both live backends against a two-revision synthetic Git repository."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def check(work, zg, worker):
    repo = work / "repo"
    repo.mkdir()
    env = dict(PATH=os.environ["PATH"], HOME=str(work), TMPDIR=str(work),
               TMP=str(work), TEMP=str(work), GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file")

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
             "-c", "core.hooksPath=/dev/null", *args], cwd=repo, env=env).decode().strip()

    git("init", "-q", "--template=", "--object-format=sha1")
    commits = []
    for factor in (2, 3):
        (repo / "money.go").write_text(
            "package money\n\nfunc CalculateAmount(n int) int {\n"
            f"    return n * {factor}\n"
            "}\n\nfunc Total(n int) int {\n    return CalculateAmount(n)\n}\n")
        git("add", "money.go")
        git("commit", "-qm", str(factor))
        commits.append(git("rev-parse", "HEAD"))

    revisions = ["--head", commits[1], "--merge-base", commits[0]]
    digests = {}
    for backend in ("v3", "aligned"):
        pair = work / backend
        log = work / (backend + ".jsonl")
        python = [sys.executable, "-B"]
        common = ["--pair", pair, "--zg", zg, *revisions]
        subprocess.run([*python, HERE / "prepare_pair.py", "--repo", repo, *common],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        adapter = HERE / "adapter"
        subprocess.run([*python, adapter / "run.py", "--backend", backend, "--case", "fixture",
                        *common, "--worker", worker, "--log", log, "--", *python,
                        adapter / "probe.py", *revisions, "--query", "CalculateAmount"],
                       env=env, check=True)
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        if len(rows) != 2 or not all(
                r["status"] == 200 and r["files"] and r["definition"]
                and r["callers"] and r["enclosing"] for r in rows):
            keys = ("side", "status", "files", "definition", "callers", "enclosing")
            raise RuntimeError(backend, [{k: r[k] for k in keys} for r in rows])
        digests[backend] = {r["side"]: r["sha256"] for r in rows}
    if digests["v3"] != digests["aligned"] or len(set(digests["aligned"].values())) != 2:
        raise RuntimeError("Expected identical backends and distinct revisions", digests)
    print("OK: text, definition, incoming, enclosing and both revisions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zg", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    cache = Path.cwd() / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ocr-smoke-", dir=cache) as work:
        check(Path(work), args.zg.resolve(strict=True), args.worker.resolve(strict=True))


if __name__ == "__main__":
    main()
