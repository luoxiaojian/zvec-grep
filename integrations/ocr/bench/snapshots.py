"""Validate offline Git inputs and materialize isolated OCR checkouts and stores."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / ".cache/ocr-r22"
PLAN = json.loads((HERE / "cohort.json").read_bytes())
MANIFEST = json.loads((HERE.parent / "snapshots.json").read_bytes())
CASES = {r["pr"].split("github.com/")[1].split("/pull/")[0].replace("/", "__") + "@" + r["head"][:7]: r
         for r in MANIFEST["cases"]}
DIFFS = json.loads((HERE / "diff.json").read_bytes())
GiB = 1024 ** 3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_env(home):
    return dict(PATH=os.environ["PATH"], HOME=str(home), LANG="en_US.UTF-8", TMPDIR=str(home),
                TMP=str(home), TEMP=str(home), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                GIT_LFS_SKIP_SMUDGE="1", GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="1",
                GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
                HF_HUB_OFFLINE="1", ZVEC_GREP_HOME=str(home / "zg"),
                ZVEC_GREP_MODEL_CACHE=str(home / "models"))


def git(repo, *args, home=None):
    env = git_env(home or Path(os.environ["TMPDIR"]))
    return sp.check_output(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
                            *args], cwd=repo, env=env, stdin=sp.DEVNULL)


def source(sources, key):
    return (sources / "repos" / (key.split("@")[0] + ".git")).resolve(strict=True)


def validate_source(sources, key):
    repo = source(sources, key)
    row = CASES[key]
    check(git(repo, "merge-base", row["base"], row["head"]).decode().strip() == row["merge_base"],
          f"{key} merge base")
    for side, commit in (("new", row["head"]), ("old", row["merge_base"])):
        tree = git(repo, "rev-parse", commit + "^{tree}").decode().strip()
        check(tree == row[side]["tree"], f"{key} {side} tree")
    check(not (repo / "objects/info/alternates").exists(), "External dependency in source data")


def validate_checkout(key, root):
    row = CASES[key]
    spec = DIFFS[key]
    if spec.get("abbrev"):
        git(root, "config", "--local", "core.abbrev", str(int(spec["abbrev"])))
    raw = git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv", row["merge_base"], row["head"])
    check(hashlib.sha256(raw).hexdigest() == spec["diff_sha256"],
          f"{key} diff mismatch, check Git version and source package")


def checkout(repo, root, commit):
    root.mkdir(parents=True)
    git(root, "init", "-q", "--template=", "--object-format=sha1")
    objects = str(repo / "objects")
    check("\n" not in objects, "Unexpected repository path")
    (root / ".git/objects/info/alternates").write_text(objects + "\n")
    if (repo / "shallow").is_file():
        shutil.copyfile(repo / "shallow", root / ".git/shallow")
    git(root, "checkout", "-q", "--detach", commit)
    check(not git(root, "status", "--porcelain", "-z", "--ignore-submodules=all"), "Dirty checkout")


def prepare(sources, key, arm, pair, zg):
    validate_source(sources, key)
    row = CASES[key]
    repo = source(sources, key)
    root = pair / "new/source"
    if arm == "native":
        checkout(repo, root, row["head"])
    else:
        import prepare_pair
        for side, commit in (("new", row["head"]), ("old", row["merge_base"])):
            spec = row[side]
            exclusions = MANIFEST["exclude_sha256"][spec["exclude"]]
            prepare_pair.build(repo, pair / side, commit, zg, spec, exclusions)
    validate_checkout(key, root)
    return root


def configure(frozen):
    check(len(CASES) == 148 and set(CASES) == set(frozen) == set(PLAN["cases"]) == set(DIFFS),
          "Unexpected cohort")
    for key, row in CASES.items():
        f = frozen[key]
        check(all(row[k] == f[k] for k in ("pr", "base", "head", "merge_base", "groups_sha256")),
              f"Wrong pinned case {key}")
        raw = json.dumps(f["groups"], sort_keys=True, separators=(",", ":")).encode()
        check(hashlib.sha256(raw).hexdigest() == row["groups_sha256"], f"Wrong groups for {key}")
