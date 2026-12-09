"""Extract the frozen LoCoMo q07 latency case and the two local CLI runtimes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile


SCOPE = "locomo-0"
DB_SHA = "5f6edf6366c40d7a800ee9669241357c3d5ac8ef7f945efbc11d4ccdf7b1ce18"
MODEL_REPO = "minishlab/potion-retrieval-32M"
MODEL_REV = "6fc8051fab2a1e0ee76689cf08c853792ac285e7"
MODEL_FILES = {
    "model.safetensors": "07609e5bd33aad37900b3fd62f4ec96f6daec88ca4d46b9d8b928bfababf6ea0",
    "tokenizer/tokenizer.json": "7d75cbc54318138807c401b0f0c9721117c628b39de8e8e0edb6cb17e0ee7d18",
}
LOC_LICENSE = "https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy(source, dest, expected=None):
    check(source.is_file() and not source.is_symlink(), f"Expected regular file: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    if expected is not None:
        check(sha(dest) == expected, f"Unexpected SHA-256: {source}")


def table_counts(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        counts = {table: db.execute("SELECT count(*) FROM " + table).fetchone()[0]
                  for table in ("events", "revisions", "parts", "vectors", "receipts")}
        ids = [r[0] for r in db.execute(
            "SELECT event FROM revisions WHERE scope=? AND branch='main' AND seq<=419 "
            "AND session_instance=? AND role=? AND actor=? ORDER BY event",
            (SCOPE, "s000001", "participant", "Caroline"))]
    check(list(counts.values()) == [419, 419, 612, 535, 419] and len(ids) == 9,
          "Unexpected LoCoMo scope or scalar matches")
    return counts, ids


def extract(args, target):
    artifacts = args.artifacts.resolve()
    timing = artifacts / "history-zvec-scalars-v1"
    migration = artifacts / "native-history-zvec-migration-v1"
    old_binary = args.sqlite_binary or artifacts / "native-history-build-v3/zg"
    new_binary = args.zvec_binary or args.repo / "rust/target/debug/zg"
    model_cache = args.model_cache or artifacts / "zg-home/models"
    original = json.loads((timing / "latency.json").read_text())
    fixture = target / "fixture"
    runtime = target / "runtime"
    for store, version in [("zvec", "new"), ("sqlite", "old")]:
        source = migration / version / SCOPE / ".zvec-grep/history"
        dest = fixture / store / ".zvec-grep/history"
        copy(source / "events.sqlite", dest / "events.sqlite", DB_SHA)
        if store == "zvec":
            # Preserve physical segments, WALs, manifest and PK/index layout.
            # Open only subsequent scratch copies with zvec (even for reads).
            collection = source / "events.zvec"
            check(not collection.is_symlink() and collection.is_dir(), "Missing native collection")
            for item in sorted(collection.rglob("*")):
                check(not item.is_symlink(), f"Unexpected link in collection: {item}")
                if item.is_file():
                    copy(item, dest / item.relative_to(source))
    counts, ids = table_counts(fixture / "sqlite/.zvec-grep/history/events.sqlite")

    for which, prefix in [(7, ""), (6, "priming-")]:
        with gzip.open(timing / f"timing-{which}-0-old.json.gz", "rt", encoding="utf-8") as file:
            case = json.load(file)
        request, response = case["request"], case["response"]
        echo = response["request"]
        check({k: v for k, v in request.items() if k != "filter"} == {k: v for k, v in echo.items() if k != "filter"}
              and {k: v for k, v in request["filter"].items() if v is not None} == {k: v for k, v in echo["filter"].items() if v is not None}
              and request["scope"] == SCOPE
              and request["embedding"] == "local/potion-retrieval-32m"
              and not request["allow_remote_history"] and response["snapshot"] == 419
              and not response["vector"]["embedded_parts"], f"Inconsistent frozen q0{which}")
        if which == 7:
            check(request["filter"] == {"session_instance": "s000001", "role": "participant", "actor": "Caroline"}
                  and len(response["hits"]) == 10, "Wrong filtered case")
        write_json(fixture / (prefix + "query.json"), request)
        write_json(fixture / (prefix + "expected.json"), response)
    copy(timing / "latency.json", fixture / "original-timings.json")

    copy(old_binary, runtime / "sqlite/zg", original["binary_sha256"]["old"])
    copy(new_binary, runtime / "zvec/zg")
    old_lib = old_binary.parent / "libzvec_c_api.dylib"
    new_lib = new_binary.parent / "libzvec_c_api.dylib"
    # Both frozen CLI binaries use @executable_path/../lib as an rpath.
    copy(old_lib, runtime / "lib/libzvec_c_api.dylib", sha(new_lib))
    subdir = Path("model2vec") / MODEL_REPO.replace("/", "--") / MODEL_REV
    for name, digest in MODEL_FILES.items():
        copy(model_cache / subdir / name, runtime / "models" / subdir / name, digest)
    copy(model_cache / subdir / "tokenizer/tokenizer_config.json",
         runtime / "models" / subdir / "tokenizer/tokenizer_config.json")
    # The downloaded-cache .complete marker contains host filesystem times.
    # The first local use verifies the assets and generates its own marker.
    notice = target / "licenses"
    copy(args.repo / "LICENSE", notice / "zg-Apache-2.0.txt")

    files = {p.relative_to(target).as_posix(): sha(p) for p in sorted(target.rglob("*")) if p.is_file()}
    write_json(fixture / "manifest.json", {
        "format_version": 1,
        "case": {"scope": SCOPE, "historical_index": 7, "historical_priming_index": 6,
                 "snapshot": 419, "counts": counts, "matching_revision_events": ids,
                 "returned_parts": 10, "source_sqlite_sha256": DB_SHA},
        "provenance": {
            "dataset": "LoCoMo10, Maharana et al., original conversation 0, extracted into native history",
            "dataset_source": "https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376",
            "dataset_license": "Creative Commons Attribution-NonCommercial 4.0 International",
            "dataset_license_url": LOC_LICENSE,
            "model_repo": MODEL_REPO, "model_revision": MODEL_REV,
            "model_source": f"https://huggingface.co/{MODEL_REPO}/tree/{MODEL_REV}",
            "model_license": "MIT (pinned Hugging Face model card)",
            "data_transform": "One session-memory benchmark scope. Historical messages, captions, revisions, lexical terms and cached Potion vectors are preserved. The two selected question-only requests and frozen retrieval responses are outside the searchable stores.",
            "source_archives": ["native-history-zvec-migration-v1/old/locomo-0",
                                "native-history-zvec-migration-v1/new/locomo-0", "history-zvec-scalars-v1"],
            "runtime_source": "zg local debug builds and zvec-rust 0.8.1 native libzvec_c_api.dylib for macOS arm64",
            "historical_binary_sha256": original["binary_sha256"],
            "packaged_binary_sha256": {"old": files["runtime/sqlite/zg"], "new": files["runtime/zvec/zg"]},
            "historical_binary_match": {"old": True, "new": files["runtime/zvec/zg"] == original["binary_sha256"]["new"]},
        },
        "files": files,
    })


def main():
    project = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="New output directory")
    ap.add_argument("--repo", type=Path, default=project)
    ap.add_argument("--artifacts", type=Path, help="Historical session-memory artifacts directory")
    ap.add_argument("--sqlite-binary", type=Path)
    ap.add_argument("--zvec-binary", type=Path)
    ap.add_argument("--model-cache", type=Path, help="Local model cache containing model2vec/")
    args = ap.parse_args()
    if args.artifacts is None:
        args.artifacts = args.repo / "benchmarks/session-memory/artifacts"
    output = args.output.resolve()
    check(not output.exists(), f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="filter-fixture-", dir=output.parent) as td:
        stage = Path(td) / "case"
        extract(args, stage)
        stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
