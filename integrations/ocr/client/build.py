"""Build and test native OCR and the shared ZG gateway client from a pinned Git checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PIN = json.loads((HERE / "frozen.json").read_bytes())
PATCH = HERE / "r18-gateway.patch"
TOOLS = "internal/config/toolsconfig/tools.json"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def build(source, out, work):
    env = dict(os.environ, CGO_ENABLED="0", GOENV="off", GOFLAGS="", GOWORK="off",
               GOTOOLCHAIN="local", GOTELEMETRY="off", TMPDIR=str(work), TEMP=str(work),
               TMP=str(work), GOTMPDIR=str(work), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file",
               GIT_TERMINAL_PROMPT="0")
    repo = work / "ocr"

    def run(*args):
        subprocess.run(args, cwd=repo, env=env, check=True)

    def read(*args):
        return subprocess.check_output(args, cwd=repo, env=env)

    subprocess.run(["git", "clone", "-q", "--no-checkout", "--no-hardlinks", source, repo],
                   cwd=work, env=env, check=True)
    run("git", "checkout", "--detach", "-q", PIN["commit"])
    toolchain = read("go", "version").decode().split()
    require(toolchain[2] == "go1.26.10", "Put Go 1.26.10 on PATH")
    arch = toolchain[2] + "." + toolchain[3].replace("/", "-")
    require(read("go", "env", "GOOS", "GOARCH") == read("go", "env", "GOHOSTOS", "GOHOSTARCH"),
            "Run tests on the target OS and architecture")
    require(sha(PATCH.read_bytes()) == PIN["patches"][PATCH.name] == PIN["clients"]["zg"]["overlay"],
            "Gateway patch changed")
    for name, digest in PIN["upstream"].items():
        require(sha((repo / name).read_bytes()) == digest, f"Unexpected upstream content in {name}")

    clients = {}
    for arm in ("native", "zg"):
        if arm == "native":
            require(not read("git", "status", "--porcelain"), "Native checkout must be clean")
            run("go", "test", "-mod=readonly", "-count=1", "./internal/tool",
                "./internal/config/toolsconfig", "./internal/config/template", "./internal/agent",
                "-run", "^Test(ExecuteGroupPlanPhase|GroupPlan|CodeSearch|ConversationToolBindings|"
                "PlanRequired|GroupingPlan|ComparisonToolDefinitions|BehaviorTemplate|NormalizeFilePatterns)")
        else:
            run("git", "apply", "--index", "--whitespace=error", PATCH)
            run("git", "diff", "--cached", "--check")
            run("git", "diff", "--cached", "--exit-code", "--", "internal/agent", TOOLS)
            run("go", "test", "-mod=readonly", "-count=1", "./internal/tool", "-run", "^TestZG")

        name = "ocr-" + arm
        binary = work / name
        run("go", "build", "-mod=readonly", "-trimpath", "-buildvcs=true",
            "-ldflags", PIN["flags"][arm], "-o", binary, "./cmd/opencodereview")
        run("go", "mod", "verify")
        run("git", "diff", "--exit-code")
        meta = read("go", "version", "-m", binary).decode()
        require("vcs.revision=" + PIN["commit"] in meta and
                ("vcs.modified=false" if arm == "native" else "vcs.modified=true") in meta,
                "Unexpected binary source revision or working tree")
        data = binary.read_bytes()
        linked = b"requires a loopback OCR_ZG_URL and OCR_ZG_TOKEN" in data
        require(linked == (arm == "zg"), "Unexpected gateway linkage")
        (tool,) = [t for t in json.loads((repo / TOOLS).read_bytes()) if t["name"] == "code_search"]
        config = json.dumps(tool, ensure_ascii=False, sort_keys=True, indent=2).encode()
        require(sha(config) == PIN["clients"][arm]["tool"], "code_search has changed")
        (work / (arm + ".json")).write_bytes(config)
        clients[arm] = dict(PIN["clients"][arm], binary=sha(data))
        print(name, sha(data), flush=True)

    same = clients == PIN["clients"]
    manifest = dict(PIN, clients=clients, toolchain=arch, matches_frozen_binaries=same)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for name in ("ocr-native", "ocr-zg", "native.json", "zg.json", "manifest.json"):
        (work / name).replace(out / name)
    print("Historical macOS arm64 binary hashes match:", same)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local open-code-review Git repository")
    parser.add_argument("--out", type=Path, required=True, help="Empty build output directory")
    args = parser.parse_args()
    os.umask(0o077)
    source, out = args.source.resolve(strict=True), args.out.resolve()
    require(out != source and source not in out.parents, "Choose an output outside the OCR checkout")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Choose an empty output directory")
    with tempfile.TemporaryDirectory(dir=out) as work:
        build(source, out, Path(work))


if __name__ == "__main__":
    main()
