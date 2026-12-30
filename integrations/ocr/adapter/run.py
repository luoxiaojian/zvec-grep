"""Run one OCR child against a pair of isolated, already indexed snapshots."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import threading

if __package__:
    from . import components, gateway
else:
    import components
    import gateway


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def binaries(backend, zg, worker, build_manifest):
    if backend not in ("aligned", "v3"):
        raise ValueError("Expected aligned or v3")
    programs = {"zg": Path(zg).resolve(strict=True)}
    if backend == "aligned":
        if not worker:
            raise ValueError("Aligned search requires --worker")
        programs["worker"] = Path(worker).resolve(strict=True)
    if not all(p.is_file() and os.access(p, os.X_OK) for p in programs.values()):
        raise ValueError("Invalid executable path")
    result = dict(programs)
    for name, path in programs.items():
        result[name + "_sha256"] = digest(path)
    if build_manifest:
        record = json.loads(Path(build_manifest).read_bytes())
        for name, path in programs.items():
            key = "original" if name == "zg" else "worker"
            if record.get(key) != result[name + "_sha256"]:
                raise ValueError(f"Unexpected {name} binary")
            for lib, expected in record["libraries"].items():
                if Path(lib).name != lib or digest(path.parent / lib) != expected:
                    raise ValueError("Unexpected runtime library")
    return result


def snapshot(pair, side, commit):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected full lower-case commit hash")
    folder = pair / side
    root, home, store = [folder / name for name in ("source", "home", "store")]
    for path in (root, home, store):
        if path.resolve(strict=True) != path or not path.is_dir():
            raise ValueError("Expected separate real directories for each snapshot")
    # Ignore inherited Git credentials, repository overrides and global config.
    git_env = dict(PATH=os.environ["PATH"], HOME=str(home), GIT_CONFIG_NOSYSTEM="1",
                   TMPDIR=str(home), TEMP=str(home), TMP=str(home),
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="1",
                   GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0")
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *args],
            cwd=root, env=git_env, stdin=subprocess.DEVNULL)

    if (git("rev-parse", "--show-toplevel", "HEAD").decode().splitlines() != [str(root), commit]
            or git("status", "--porcelain", "-z", "--ignore-submodules=all")):
        raise ValueError(f"Wrong or dirty checkout for {side}")
    config = json.loads((home / ".zvec-grep/config.json").read_bytes())
    meta = json.loads((store / "manifest.json").read_bytes())
    schema = json.loads((store / "index/schema.json").read_bytes())
    if (config.get("workspaceStorage") != {str(root): str(store)}
            or meta["sourceRoot"]["recordedPath"] != str(root)
            or meta["index"]["state"] != "enabled"
            or meta["index"]["descriptor"].get("graph") is not True
            or schema.get("fts_only") is not True or schema["fts"] != meta["index"]["descriptor"]["fts"]
            or not (store / "index/graph/graph.sqlite").is_file()):
        raise ValueError(f"Wrong ZG index binding for {side}")
    return dict(root=root, home=home, store=store)


@contextmanager
def bridge(*, backend, case, pair, head, merge_base, zg, log, worker=None, build_manifest=None):
    """Yield only the OCR transport variables. Keep the context open until OCR exits."""
    pair = Path(pair).resolve(strict=True)
    log = Path(log).resolve()
    programs = binaries(backend, zg, worker, build_manifest)
    desc = dict(id=case, head=head, merge_base=merge_base)
    with ExitStack() as stack:
        # Do not let another live arm reuse a pair's writable stores.
        lock = stack.enter_context(open(pair / ".ocr.lock", "a", opener=lambda p, f:
                                          os.open(p, f | os.O_NOFOLLOW, 0o600)))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for side, revision in gateway.SIDES.items():
            if log.is_relative_to(pair / side):
                raise ValueError("Put private logs outside source, home and store")
            desc[side] = {**snapshot(pair, side, desc[revision]), **programs}
        stream = stack.enter_context(open(log, "x", encoding="utf-8",
                                          opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW, 0o600)))
        if backend == "v3":
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ocr-zg-", dir=pair)))
            backends = {s: stack.enter_context(gateway._daemon(desc[s], scratch / s))
                        for s in gateway.SIDES}
        else:
            backends = {s: components.Search(desc[s]) for s in gateway.SIDES}
            for search in backends.values():
                stack.callback(search.close)
            stream = components.ComponentLog(stream, backends)
        token = secrets.token_hex(32)
        handler = gateway._handler(desc, backends, token, stream, programs["zg_sha256"])
        server = stack.enter_context(gateway._Server((gateway.HOST, 0), handler))
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield dict(OCR_ZG_URL=f"http://{gateway.HOST}:{server.server_port}/code_search",
                       OCR_ZG_TOKEN=token)
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("v3", "aligned"), required=True)
    parser.add_argument("--case", required=True, help="Local experiment label")
    parser.add_argument("--pair", required=True, type=Path, help="Contains new/ and old/")
    parser.add_argument("--head", required=True)
    parser.add_argument("--merge-base", required=True)
    parser.add_argument("--zg", type=Path, required=True)
    parser.add_argument("--worker", type=Path, help="zg-components, required for aligned")
    parser.add_argument("--build-manifest", type=Path, help="Verify program and library SHA-256")
    parser.add_argument("--log", required=True, type=Path, help="New private JSONL file")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS...]")
    options = vars(parser.parse_args())
    command = options.pop("command")
    if not command or command[0] != "--" or len(command) < 2:
        parser.error("Supply -- COMMAND [ARGS...]")
    if options["backend"] == "aligned" and options["worker"] is None:
        parser.error("--worker is required for aligned")
    os.umask(0o077)
    with bridge(**options) as env:
        return subprocess.call(command[1:], env={**os.environ, **env})


if __name__ == "__main__":
    raise SystemExit(main())
