"""Build pinned OCR clients and both ZG backends. No model access."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=Path, default=HERE.parents[2] / ".cache/ocr-r22/clients")
    parser.add_argument("--only", choices=("ocr", "zg"))
    parser.add_argument("--ocr-source", type=Path, help="Use an existing open-code-review Git clone")
    args = parser.parse_args()
    os.umask(0o077)
    repo = HERE.parents[2]
    target = args.clients.resolve()
    cohort = json.loads((HERE / "cohort.json").read_bytes())
    env = {k: v for k, v in os.environ.items() if k not in
           ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "OCR_LLM_TOKEN", "OCR_ZG_TOKEN")}
    cache = repo / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as tmp:
        env.update(TMPDIR=tmp, TEMP=tmp, TMP=tmp, GOTMPDIR=tmp)
        run = lambda *cmd: sp.run(cmd, env=env, cwd=repo / "rust", check=True)
        if args.only != "zg":
            run(sys.executable, "-B", HERE / "judge/prepare.py")
            if target.exists() and any(target.iterdir()):
                raise SystemExit("Clients directory is not empty. Use --only zg or choose --clients.")
            if args.ocr_source:
                upstream = args.ocr_source.resolve(strict=True)
            else:
                upstream = Path(tmp) / "ocr-source"
                run("git", "init", "-q", "--bare", "--template=", "--initial-branch=ocr", upstream)
                run("git", "-C", upstream, "fetch", "--no-tags", "--depth=1",
                    "https://github.com/alibaba/open-code-review.git",
                    cohort["ocr_commit"] + ":refs/heads/ocr")
            run(sys.executable, "-B", repo / "integrations/ocr/client/build.py",
                "--source", upstream, "--out", target)
        if args.only != "ocr":
            env["CARGO_TARGET_DIR"] = str(repo / "rust/target")
            for binary, feature in (("zg", "zg-engine/fts-only"), ("zg-components", "ocr-components")):
                run("cargo", "build", "--locked", "--release", "-p", "zg-cli", "--bin", binary,
                    "--features", feature)
            folder = repo / "rust/target/release"
            run(sys.executable, "-B", repo / "integrations/ocr/smoke.py",
                "--zg", folder / "zg", "--worker", folder / "zg-components")


if __name__ == "__main__":
    main()
