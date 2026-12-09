#!/usr/bin/env python3
"""Build an instrumented copy of the current zvec history CLI in a fresh directory."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", type=Path, required=True, help="Rust workspace containing Cargo.toml")
    parser.add_argument("--out", type=Path, required=True, help="new directory for source, target and log")
    parser.add_argument("--one-handle", action="store_true", help="also build the disposable single-handle experiment")
    args = parser.parse_args()
    rust = args.rust.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(rust):
        parser.error("place --out outside the input Rust workspace")
    out.mkdir(parents=True, exist_ok=False)
    source = out / "rust"
    shutil.copytree(rust, source, ignore=shutil.ignore_patterns("target", ".git", "node_modules"))
    patches = ["timing.patch"]
    if args.one_handle:
        patches.append("one-handle.patch")
    for name in patches:
        with Path(__file__).with_name(name).open("rb") as patch:
            subprocess.run(["patch", "-p1"], stdin=patch, cwd=source, check=True)
    build = ["cargo", "build", "--locked", "--offline", "-p", "zg"]
    env = dict(os.environ, CARGO_TARGET_DIR=str(source / "target"))
    with (out / "build.log").open("wb") as log:
        result = subprocess.run(build, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"cargo exited {result.returncode}. See {out / 'build.log'}")
    print(json.dumps({"binary": str(source / "target/debug/zg"), "build": build}))


if __name__ == "__main__":
    main()
