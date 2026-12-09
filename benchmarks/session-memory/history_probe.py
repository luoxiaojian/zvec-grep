"""Live, retrieval-only exercise of the native history interface on pinned LME/LoCoMo inputs."""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from bench import ARTIFACTS, DATA, OMNI, REVISION
from cachly_replay import DATA_SHA256


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class HistoryClient:
    """One host-owned workspace and scope. The model only sees returned context."""
    def __init__(self, binary, workspace, scope, backend="direct"):
        self.binary, self.workspace, self.scope, self.backend = binary, workspace, scope, backend
        self.workspace.mkdir(exist_ok=True, parents=True)

    def call(self, action, payload):
        env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ}
        env["ZVEC_GREP_HOME"] = str(ARTIFACTS / "zg-home")
        result = subprocess.run([self.binary, "--history", action, "--mode", self.backend,
                                 "--root", self.workspace], input=json.dumps(payload),
                                env=env, capture_output=True, text=True, check=False, timeout=600)
        if result.returncode:
            raise RuntimeError(f"zg history {action} failed: {result.stderr[-1800:]}")
        return json.loads(result.stdout)

    def add(self, events):
        return self.call("apply", events)

    def search(self, question, reserve, vector_projection="body"):
        return self.call("search", dict(scope=self.scope, query=question, mode="hybrid",
                                       embedding="local/potion-retrieval-32m", vector_projection=vector_projection, limit=20,
                                       candidate_limit=20, max_bytes=24576, vector_reserve=reserve))


def sessions(suite, row):
    if suite == "lme":
        for i, (sid, date, turns) in enumerate(zip(row["haystack_session_ids"], row["haystack_dates"],
                                                   row["haystack_sessions"], strict=True)):
            yield i, sid, date, turns
    else:
        conv = row["conversation"]
        for key in sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k[8:])):
            yield int(key[8:]), key, conv[key + "_date_time"], conv[key]


def events(suite, row, scope):
    """Import only source history. Evaluation annotations and upstream retrieval hints stay out."""
    for index, _, date, turns in sessions(suite, row):
        for pos, turn in enumerate(turns):
            event_id = f"s{index:06d}-m{pos:06d}"
            data = dict(scope=scope, kind="append", event_id=event_id, idempotency_key=event_id,
                        session_instance=f"s{index:06d}", source_order=pos,
                        recorded_time=dict(literal=date, origin="session", precision="minute"))
            if suite == "lme":
                data.update(role=turn["role"], parts=[dict(part_id="body", kind="text", text=turn["content"])])
            else:
                data.update(role="participant", actor=turn["speaker"],
                            parts=[dict(part_id="body", kind="text", text=turn["text"])])
                data["metadata"] = {"source_turn_id": turn["dia_id"]}
                if "blip_caption" in turn:
                    data["parts"].append(dict(part_id="caption", kind="caption", text=turn["blip_caption"]))
                if "img_url" in turn:
                    data["parts"].append(dict(part_id="image", kind="attachment_ref",
                                              metadata={"urls": turn["img_url"]}))
            yield data


def source_map(suite, row):
    """Evaluator-only provenance. A LongMemEval answer_ session ID reveals gold."""
    for index, sid, _, turns in sessions(suite, row):
        session = f"s{index:06d}"
        records = []
        legacy_pos = 0
        for pos, turn in enumerate(turns):
            event_id = f"{session}-m{pos:06d}"
            allowed = (bool(turn["content"].replace("<|endoftext|>", "").strip()) if suite == "lme"
                       else turn["speaker"] in (row["conversation"]["speaker_a"], row["conversation"]["speaker_b"]))
            entry = dict(event_id=event_id, source_pos=pos)
            if allowed:
                entry["legacy_file"] = f"{session}-m{legacy_pos:06d}.txt"
                legacy_pos += 1
            if suite == "locomo":
                entry.update({k:turn[k] for k in ("dia_id", "query", "re-download") if k in turn})
            records.append(entry)
        yield dict(session_instance=session, source_session_id=sid, records=records)


def text_parts(events):
    return {e["event_id"]: {p["part_id"]: p["text"] for p in e["parts"] if p.get("text")}
            for e in events}


def visible_events(hits, parts):
    """Event touch and conservative whole-source-message coverage from delivered byte spans."""
    coverage = collections.defaultdict(lambda: collections.defaultdict(list))
    for hit in hits:
        ref = hit["evidence"]
        event, part = ref["event_id"], ref["part_id"]
        start, end = ref["byte_start"], ref["byte_end"]
        raw = parts[event][part].encode()
        if not (0 <= start < end <= len(raw) and raw[start:end].decode() == hit["text"]):
            raise ValueError(f"invalid delivered evidence span: {event}/{part}")
        coverage[event][part].append((start,end))
    complete = set()
    for event, by_part in coverage.items():
        for part, text in parts[event].items():
            end = 0
            for lo, hi in sorted(by_part.get(part, [])):
                if lo > end:
                    break
                end = max(end, hi)
            if end != len(text.encode()):
                break
        else:
            complete.add(event)
    return set(coverage), complete


def questions(suite, row, requested, all_rows):
    # Kept separate from events(); the program never sends gold to zg.
    if suite == "lme":
        ids = set(row["answer_session_ids"])
        gold = [f"s{i:06d}-m{j:06d}" for i, sid, _, turns in sessions(suite, row) if sid in ids
                for j, msg in enumerate(turns) if msg.get("has_answer")]
        known = set(row["haystack_session_ids"])
        resolved = ids <= known and all(
            msg["content"].replace("<|endoftext|>", "").strip() for _, sid, _, turns in sessions(suite, row)
            if sid in ids for msg in turns if msg.get("has_answer"))
        yield row["question_id"], row["question"], gold, row["question_type"], resolved
    else:
        ids = {turn["dia_id"]: f"s{i:06d}-m{j:06d}" for i, _, _, turns in sessions(suite, row)
               for j, turn in enumerate(turns)}
        qa = [(i, q) for i, q in enumerate(row["qa"]) if q["category"] in (1, 2, 3, 4)]
        for i, q in (qa if all_rows else qa[:requested]):
            labels = list(dict.fromkeys(q["evidence"]))
            yield str(i), q["question"], [ids[x] for x in labels if x in ids], q["category"], all(x in ids for x in labels)


def gzline(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args):
    os.umask(0o077)
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    binary = args.zg.resolve(strict=True)
    inputs = {s: OMNI / DATA[s] for s in ("lme", "locomo")}
    checksums = {s: sha(p) for s,p in inputs.items()}
    if checksums != DATA_SHA256:
        raise ValueError("dataset hash differs from pinned benchmark input")
    observed_rev = subprocess.check_output(["git", "-C", OMNI, "rev-parse", "HEAD"], text=True).strip()
    if observed_rev != REVISION:
        raise ValueError("Omni checkout differs from pinned revision")
    manifest = dict(kind="live native retrieval only", omni_commit=REVISION,
                    binary_sha256=sha(binary), script_sha256=sha(Path(__file__)),
                    inputs=checksums, model="local/potion-retrieval-32m",
                    budget_utf8_bytes=24576, limit=20, candidate_limit=20, reserves=[0,10],
                    vector_projection=args.vector_projection,
                    lme_prefix=args.lme_prefix, locomo_per_conversation=args.locomo_per_conversation,
                    all=args.all, metrics=dict(any="any labeled source event touched", all="all labeled events touched",
                        any_whole="one or more labeled events delivered with every text/caption byte",
                        all_whole="all labeled events delivered with every text/caption byte"),
                    source_map="evaluator-only, never passed to zg",
                    bike_case="lme:76, reported separately when outside prefix")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    totals = collections.defaultdict(collections.Counter)
    with (gzip.open(output / "writes.jsonl.gz", "wt") as writes,
          gzip.open(output / "retrieval.jsonl.gz", "wt") as traces,
          gzip.open(output / "source-map.jsonl.gz", "wt") as mappings):
        for suite, path in inputs.items():
            rows = json.loads(path.read_text())
            selected = range(len(rows)) if args.all or suite == "locomo" else sorted(set(range(args.lme_prefix)) | {76})
            for index in selected:
                row, scope = rows[index], f"{suite}-{index}"
                client = HistoryClient(binary, output / "workspaces" / scope, scope)
                source = list(events(suite, row, scope))
                parts = text_parts(source)
                for session in source_map(suite, row):
                    gzline(mappings, dict(scope=scope, **session))
                # Keep requests bounded and preserve source order across batches.
                for start in range(0, len(source), 64):
                    batch = source[start:start + 64]
                    result = client.add(batch)
                    assert len(result["receipts"]) == len(batch)
                    gzline(writes, dict(scope=scope, events=batch, receipts=result["receipts"]))
                group = "bike" if suite == "lme" and not args.all and index == 76 and args.lme_prefix <= 76 else suite
                for qid, query, gold, category, mapped in questions(suite, row, args.locomo_per_conversation, args.all):
                    labels = set(gold)
                    for reserve in [0,10]:
                        begin = time.monotonic()
                        result = client.search(query, reserve, args.vector_projection)
                        hits, whole = visible_events(result["hits"], parts)
                        assert result["returned_bytes"] == len(result["context"].encode()) <= 24576
                        assert result["snapshot"] == len(source)
                        yes = bool(labels) and mapped
                        totals[group,reserve].update(queries=1, eligible=int(yes), any=int(yes and bool(hits & labels)),
                                                     all=int(yes and labels <= hits),
                                                     any_whole=int(yes and bool(whole & labels)),
                                                     all_whole=int(yes and labels <= whole),
                                                     returned_bytes=result["returned_bytes"])
                        gzline(traces, dict(scope=scope, question_id=qid, category=category, query=query,
                                            reserve=reserve, elapsed=time.monotonic()-begin, tool_output=result,
                                            evaluation=dict(gold=gold, eligible=yes, hit=sorted(hits & labels),
                                                            whole_hit=sorted(whole & labels))))
                print(scope, len(source), "events", flush=True)
    summary = {f"{s}-reserve{r}": dict(v) for (s,r),v in totals.items()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest["output_sha256"] = {name: sha(output/name) for name in ("source-map.jsonl.gz","writes.jsonl.gz","retrieval.jsonl.gz","summary.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zg", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new, exclusive run directory")
    p.add_argument("--vector-projection", choices=("body", "attributed"), default="body")
    p.add_argument("--all", action="store_true", help="all 500 LME and 1540 LoCoMo questions")
    p.add_argument("--lme-prefix", type=int, default=12, choices=range(501), metavar="0..500")
    p.add_argument("--locomo-per-conversation", type=int, default=5)
    args=p.parse_args()
    if args.locomo_per_conversation <= 0: p.error("positive question count required")
    run(args)
