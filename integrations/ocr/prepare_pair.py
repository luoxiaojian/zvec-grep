"""Build two clean, independently bound FTS + graph stores from local Git objects."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from adapter.run import snapshot

SPECS = Path(__file__).with_name("snapshots.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exclude_globs(paths):
    """R22 grouped literal siblings to stay within the globs limit on FreeCAD."""
    groups = defaultdict(list)
    for path in paths:
        require(re.fullmatch(r"[\w./ +@-]+", path), "Expected a literal relative path")
        parent, _, name = path.rpartition("/")
        groups[parent + "/" if parent else ""].append(name)
    for parent, siblings in groups.items():
        for i in range(0, len(siblings), 24):
            batch = siblings[i:i+24]
            pattern = batch[0] if len(batch)==1 else "{" + ",".join(batch) + "}"
            yield "!/" + parent + pattern


def exclusions(file_list, digests):
    if not digests:
        return []
    available = {hashlib.sha256(name).hexdigest(): name for name in file_list.split(b"\0") if name}
    require(set(digests) <= available.keys(), "Historical exclusion path missing")
    return [available[key].decode() for key in digests]


def build(repo, folder, commit, zg, spec, digests):
    home, source, store = (folder / part for part in ("home", "source", "store"))
    home.mkdir(parents=True)
    source.mkdir()
    env = dict(PATH=os.environ["PATH"], LANG="en_US.UTF-8", HOME=str(home),
               ZVEC_GREP_HOME=str(home / "zg"), ZVEC_GREP_MODEL_CACHE=str(home / "models"),
               TMPDIR=str(home), TEMP=str(home), TMP=str(home), HF_HUB_OFFLINE="1",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="file", GIT_NO_REPLACE_OBJECTS="1", GIT_LFS_SKIP_SMUDGE="1",
               GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", RUST_MIN_STACK="67108864",
               RAYON_NUM_THREADS="3", TOKIO_WORKER_THREADS="2")

    def git(root, *args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null",
                                        "-c", "core.fsmonitor=false", *args], env=env,
                                       cwd=root, stdin=subprocess.DEVNULL)

    tree = git(repo, "rev-parse", commit+"^{tree}").decode().strip()
    require(not spec or tree==spec["tree"], "Unexpected Git tree")
    objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    require(objects.startswith(b"/") and objects.count(b"\n")==1, "Invalid objects directory")
    git(source, "init", "-q", "--template=")
    (source / ".git/objects/info/alternates").write_bytes(objects)
    shallow = Path(os.fsdecode(git(repo, "rev-parse", "--path-format=absolute",
                                    "--git-path", "shallow").rstrip(b"\n")))
    if shallow.is_file():
        (source / ".git/shallow").write_bytes(shallow.read_bytes())
    git(source, "checkout", "-q", "--detach", commit)
    paths = exclusions(git(source, "ls-files", "-z"), digests) if digests else []
    cmd = [zg, "--index", ".", "--mode", "direct", "--graph", "--color", "never",
           "--index-dir", store, "--embedding", "local/potion-code-16m-v2"]
    for pattern in exclude_globs(paths):
        cmd.extend(["--glob", pattern])
    log = folder / "index.log"
    with log.open("xb") as fp:
        r = subprocess.run(cmd, cwd=source, env=env, stdin=subprocess.DEVNULL, stdout=fp,
                           stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    require(r.returncode==0 and re.search(r"\b0 failed\b", text), f"Check index log {log}")
    snapshot(folder.parent, folder.name, commit)
    fts = json.loads((store / "index/schema.json").read_bytes())["fts"]
    if spec:
        require(fts==dict(tokenizer="standard",filters=spec["filters"],extraParams={}),
                "Unexpected historical FTS settings")
    status = subprocess.check_output([zg, "--status", "--mode", "direct", "--check-ready",
                                      "--color", "never"], cwd=source, env=env, stdin=subprocess.DEVNULL)
    require(os.fsencode(store) in status, "Wrong selected store")
    return dict(commit=commit, tree=tree, excluded=len(paths), fts=fts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pair", required=True, type=Path, help="New private directory")
    parser.add_argument("--zg", required=True, type=Path, help="The FTS-only build of zg")
    parser.add_argument("--head", required=True)
    parser.add_argument("--merge-base", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    repo, pair, zg = args.repo.resolve(strict=True), args.pair.resolve(), args.zg.resolve(strict=True)
    require(not pair.is_relative_to(repo), "Keep the pair outside the reviewed repository")
    commits = dict(new=args.head, old=args.merge_base)
    require(all(re.fullmatch("[a-f0-9]{40}", c) for c in commits.values()), "Expected two full SHAs")
    specs = json.loads(SPECS.read_bytes())
    case = next((c for c in specs["cases"] if c["head"]==args.head), None)
    require(not case or case["merge_base"]==args.merge_base, "Wrong merge base for this R22 head")
    pair.mkdir(parents=True, exist_ok=False)
    record = dict(historical=bool(case))
    for side, commit in commits.items():
        spec = case[side] if case else None
        digests = specs["exclude_sha256"][spec["exclude"]] if spec else []
        record[side] = build(repo, pair / side, commit, zg, spec, digests)
    (pair / "pair.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record))


if __name__=="__main__":
    main()
