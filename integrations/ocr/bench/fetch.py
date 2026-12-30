"""Prepare selected AACR Git snapshots from the official repository archives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from snapshots import HERE, BASE, CASES, DIFFS, check

HF = "https://huggingface.co/datasets/Alibaba-Aone/aacr-bench-repos/resolve/main/repos/"
ALLOWED = re.compile(r"shallow|objects/(?:pack/pack-[0-9a-f]{40}\.(?:idx|pack|rev)|[0-9a-f]{2}/[0-9a-f]{38})")


def install(path, name, record, archives):
    stamp = record["sha256"]
    if path.exists():
        check(not path.is_symlink() and (path / "verified").read_text() == stamp,
              f"Unexpected local copy in {path}, choose a fresh --sources")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        filename = name + ".tar.gz"
        archive = (archives or Path(temp)) / filename
        if not archives:
            with urlopen(HF + filename, timeout=180) as src, archive.open("xb") as out:
                shutil.copyfileobj(src, out, 1024**2)
        with archive.open("rb") as stream:
            check(archive.stat().st_size == record["size"] and
                  hashlib.file_digest(stream, "sha256").hexdigest() == stamp,
                  f"Archive size or SHA-256 mismatch for {filename}")
        repo = Path(temp) / "snapshot"
        git(path.parent, "init", "--bare", "-q", "--template=", "--object-format=sha1", str(repo))
        prefix = name + "/.git/"
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                # Never install hooks, remotes, configs, links, or working files.
                rel = member.name.removeprefix(prefix)
                if rel == member.name or not member.isfile() or not ALLOWED.fullmatch(rel):
                    continue
                target = repo / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out, 1024**2)
        (repo / "verified").write_text(stamp)
        repo.rename(path)


def git(repo, *args, attributes=None):
    env = dict(PATH=os.environ["PATH"], HOME=str(repo.parent), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file",
               GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0", TMPDIR=str(repo.parent))
    if attributes:
        env["GIT_ATTR_SOURCE"] = attributes
    return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=repo, env=env)


def verify(repo, row, diff):
    head, base, old = row["head"], row["base"], row["merge_base"]
    check(git(repo, "merge-base", head, base).decode().strip() == old, "Wrong merge base")
    trees = git(repo, "rev-parse", head + "^{tree}", old + "^{tree}").decode().splitlines()
    check(trees == [row["new"]["tree"], row["old"]["tree"]], "Wrong trees")
    objects = git(repo, "rev-list", "--objects", "--no-object-names", "--missing=print", *trees)
    check(b"?" not in objects, "Incomplete Git objects")
    raw = git(repo, "-c", f"core.abbrev={diff['abbrev']}", "diff", "--binary", "--no-ext-diff",
              "--no-textconv", old, head, attributes=head)
    check(hashlib.sha256(raw).hexdigest() == diff["diff_sha256"], "Historical diff mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--case", action="append", help="Repeatable case ID")
    selector.add_argument("--all", action="store_true")
    parser.add_argument("--sources", type=Path, default=BASE / "sources")
    parser.add_argument("--archives", type=Path, help="Read official .tar.gz files here instead of downloading")
    args = parser.parse_args()
    os.umask(0o077)
    data = (HERE / "pools.json").read_bytes()
    check(hashlib.sha256(data).hexdigest() == "62332d768777d9aafeb22754eaad4fac021e8c3e7caaf0ce28cf44aaee2b308e",
          "Changed source manifest")
    pools = json.loads(data)
    ids = sorted(CASES) if args.all else args.case
    if set(ids) - CASES.keys():
        parser.error("Unknown case ID")
    root = args.sources.resolve() / "repos"
    root.mkdir(parents=True, exist_ok=True)
    for n, key in enumerate(ids, 1):
        print(f"[{n}/{len(ids)}] {key}", flush=True)
        name = key.split("@")[0]
        record = pools[name + ".tar.gz"]
        repo = root / (name + ".git")
        install(repo, name, record, args.archives)
        verify(repo, CASES[key], DIFFS[key])
    print(f"Verified {len(ids)} PRs")


if __name__ == "__main__":
    main()
