"""Export complete native search or context receipts into a fresh Omni step-2 arm."""
from contextlib import contextmanager
import gzip
from itertools import zip_longest
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from cachly_replay import DATA_SHA256

BACKEND = "zg-history"


def native_text(hit):
    body = hit["text"]
    speaker = hit["role"] if hit.get("actor") is None else hit["actor"]
    if not hit.get("session_block") and speaker and not body.startswith(speaker + ":"):
        body = f"{speaker}: {body}"
    stamp = hit.get("recorded_time")
    return f"[{stamp['literal']}] {body}" if stamp else body


def verified_trace(directory, name, digest):
    with (directory / "manifest.json").open() as f:
        metadata = json.load(f)
    expected = metadata.get("output_sha256", {}).get(name)
    path = directory / name
    if not expected or digest(path) != expected:
        raise ValueError(f"Incomplete or changed {name} in {directory}")
    return metadata, path


def select(path, suite, reserve):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["scope"].split("-",1)[0] == suite and row["reserve"] == reserve:
                yield row


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_questions(suite, rows):
    for idx, row in enumerate(rows):
        if suite == "lme":
            yield idx, row["question_id"], f"lme:{idx}", row["question"], row
        else:
            for pos, qa in enumerate(row["qa"]):
                if qa["category"] in (1, 2, 3, 4):
                    yield idx, str(pos), f"locomo:{idx}:{pos}", qa["question"], row


def check_payload(payload, scope, snapshot):
    body = payload["context"]
    require(isinstance(body,str) and len(body.encode()) == payload["returned_bytes"], "tool context byte count")
    seen = set()
    lines = []
    for hit in payload["hits"]:
        ref = hit["evidence"]
        require((ref["scope"],ref["branch"],ref["snapshot"])==(scope,"main",snapshot), "tool scope or snapshot")
        text = hit["text"]
        require(0 <= ref["byte_start"] < ref["byte_end"] and len(text.encode()) == ref["byte_end"]-ref["byte_start"],
                "tool evidence span")
        lines.append(native_text(hit))
        seen.add(ref["event_id"])
    require(len(seen)<=20 and "\n".join(lines)==body, "returned text does not match source-evidence hits")
    return body


def make_payload(suite, version, rows, retrieval, context_records, expected_count):
    # Reuse the pinned writer's groups, metadata, conversational wrappers and
    # empty-result status. Ground truth appears only in LME's scoring fields.
    from locomo.locomo_common import group_id_for
    from longmemeval.lme_common import build_search_entry, classify_search_status, user_id_for
    from utils.prompts import CONTEXT_TEMPLATE, DUAL_SPEAKER_TEMPLATE

    streams = [source_questions(suite,rows), retrieval]
    if context_records is not None:
        streams.append(context_records)
    groups = {}
    count = 0
    for items in zip_longest(*streams):
        require(all(i is not None for i in items), "incomplete or extra question receipt")
        (idx, source_id, qid, question, row), found = items[:2]
        scope = f"{suite}-{idx}"
        require((found["scope"],found["question_id"],found["query"])==(scope,source_id,question),
                f"{qid} question identity, order or text changed")
        search = found["tool_output"]
        snapshot = search["snapshot"]
        body = check_payload(search,scope,snapshot)
        elapsed = found["elapsed"]
        if context_records is not None:
            rec = items[2]
            require((rec["id"],rec["scope"],rec["query"],rec["exit_code"])==(qid,scope,question,0),
                    f"{qid} context receipt identity")
            wanted = dict(scope=scope,branch="main",snapshot=snapshot,seeds=[h["evidence"] for h in search["hits"]],
                          max_bytes=24576)
            require(rec["request"]==wanted, f"{qid} context seeds differ from selected search")
            seeds = {(r["event_id"],r["revision"]) for r in wanted["seeds"]}
            refs = [hit["evidence"] for hit in rec["response"]["hits"]]
            require(all((r["event_id"],r["revision"]) in seeds for r in refs), "context contains an unseeded event")
            body = check_payload(rec["response"],scope,snapshot)
            elapsed += rec["elapsed_s"]
        require(isinstance(elapsed, (int,float)) and math.isfinite(elapsed) and elapsed>=0, "invalid duration")
        status = classify_search_status(body)
        if suite == "lme":
            text = CONTEXT_TEMPLATE.format(memories=body)
            entry = build_search_entry(row,context=text,duration_ms=elapsed*1000,status=status)
            groups[user_id_for(version,idx)] = [entry]
        else:
            c = row["conversation"]
            text = DUAL_SPEAKER_TEMPLATE.format(speaker_1=c["speaker_a"], speaker_2=c["speaker_b"],
                                                speaker_1_memories=body, speaker_2_memories=body)
            groups.setdefault(group_id_for(idx),[]).append(dict(query=question,context=text,
                                                               duration_ms=elapsed*1000,status=status))
        count += 1
    require(count == expected_count, f"{suite} requires {expected_count} questions, found {count}")
    return groups


def import_run(args, harness):
    harness.check_harness()
    suite, version = args.suite,args.version
    target = harness.OMNI / "results" / suite / f"{BACKEND}-{version}"
    if target.exists():
        raise ValueError(f"Results already exist at {target}. Choose a new version.")
    run = args.run.resolve()
    meta, path = verified_trace(run,"retrieval.jsonl.gz",harness.digest)
    require(meta.get("kind")=="live native retrieval only" and meta.get("all") is True, "a completed --all native run is required")
    source = harness.OMNI / harness.DATA[suite]
    require(meta["omni_commit"]==harness.REVISION and meta["inputs"].get(suite)==DATA_SHA256[suite]
            and all(DATA_SHA256.get(s) == v for s,v in meta["inputs"].items())
            and harness.digest(source)==DATA_SHA256[suite], "incompatible dataset or harness")
    require(meta["limit"]==20 and args.reserve in meta["reserves"], "requested retrieval configuration is absent")
    require((args.delivery=="context")==bool(args.context_run), "--context-run is required only for context delivery")
    ctx_rows = None
    provenance = dict(retrieval="history-import",delivery=args.delivery,reserve=args.reserve,
                      run=str(run),native_manifest_sha256=harness.digest(run/"manifest.json"),
                      native_receipts_sha256=meta["output_sha256"]["retrieval.jsonl.gz"],binary_sha256=meta["binary_sha256"],
                      embedding=meta["model"],vector_projection=meta.get("vector_projection","body"),
                      granularity=meta.get("granularity",{}).get(suite,"message"),
                      candidate_limit=meta["candidate_limit"],budget_utf8_bytes=meta["budget_utf8_bytes"],
                      importer_sha256=harness.digest(Path(__file__)))
    if args.context_run:
        directory = args.context_run.resolve()
        context, receipts = verified_trace(directory,"receipts.jsonl.gz",harness.digest)
        require(context["search_manifest"]==provenance["native_manifest_sha256"], "context belongs to another retrieval run")
        ctx_rows = select(receipts,suite,args.reserve)
        provenance.update(context_run=str(directory), context_manifest_sha256=harness.digest(directory/"manifest.json"),
                          context_binary_sha256=context["binary_sha256"], context_receipts_sha256=context["output_sha256"]["receipts.jsonl.gz"])
    scripts = str((harness.OMNI / "scripts").resolve())
    sys.path.insert(0,scripts)
    try:
        with source.open() as f:
            payload = make_payload(suite,version,json.load(f),select(path,suite,args.reserve),ctx_rows,harness.EXPECTED[suite])
    finally:
        sys.path.remove(scripts)
    target.mkdir(exist_ok=False,parents=True)
    try:
        search_file = target / f"{BACKEND}_{suite}_search_results.json"
        search_file.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
        provenance.update(harness.protocol(source),search_sha256=harness.digest(search_file))
        (target/"retrieve.json").write_text(json.dumps(provenance,indent=2))
        (target/".step_2_done").touch(exist_ok=False)
    except Exception:
        shutil.rmtree(target)
        raise
    print(f"Imported {harness.EXPECTED[suite]} {BACKEND} results into {target}")


@contextmanager
def answer_harness(omni):
    """Add a read-only result label to argparse in a private copy of the runner."""
    with tempfile.TemporaryDirectory(prefix="zg-history-answer-") as tmp:
        view = Path(tmp)
        shutil.copytree(omni/"scripts",view/"scripts",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        for name in ("data","configs","results"):
            (view/name).symlink_to((omni/name).resolve(), target_is_directory=True)
        with (view/"scripts/client_factory/__init__.py").open("a") as f:
            f.write(f"\nSUPPORTED_LIBS = [*SUPPORTED_LIBS, {BACKEND!r}]\n")
        yield view
