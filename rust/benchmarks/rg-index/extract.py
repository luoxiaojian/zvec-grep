"""Extract the Round 20 large-repository literal sample without sharing trace bodies."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

CASES = ("12", "76", "145", "135", "60")
QUOTAS = {"hit": 2, "miss": 1, "truncated": 1, "timeout": 3}


def select(event):
    if event["type"] != "tool_call" or event.get("tool_name") != "code_search":
        return None
    args = json.loads(event["arguments"])
    text = args.get("search_text", "")
    result = event["result"]
    if (args.get("file_patterns") or args.get("use_perl_regexp")
            or args.get("side", "new") != "new" or not text.strip()
            or "\n" in text or len(result) > 65536):
        return None
    if result.startswith("git grep timed out"):
        kind = "timeout"
    elif not event["ok"]:
        return None
    elif result.startswith("Note: Showing"):
        kind = "truncated"
    elif result == "No matches found":
        kind = "miss"
    else:
        kind = "hit"
    return kind, text, args.get("case_sensitive", False)


def extract(root, case_id, manifest, plan):
    source = json.loads((root / "sources" / f"{case_id}.json").read_bytes())
    queries = []
    counts = Counter()
    seen = set()
    for arm in ("al1", "am1"):
        run = f"{case_id}-{arm}"
        folder = root / "public" / "runs" / run
        status = json.loads((folder / "status.json").read_bytes())
        if (status["kind"] != "a" or status["binary"] != plan["frozen"]["study-source/round20/ocr-native"]
                or any(source[k] != status[k] for k in ("head", "merge_base"))):
            raise ValueError(f"Unexpected OCR binary or revision in {run}")
        trace = folder / "trace.jsonl"
        digest = hashlib.sha256()
        with trace.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                digest.update(raw)
                if b'"tool_name":"code_search"' not in raw:
                    continue
                event = json.loads(raw)
                selection = select(event)
                if selection is None:
                    continue
                kind, text, sensitive = selection
                if (text, sensitive) in seen or counts[kind] == QUOTAS[kind]:
                    continue
                seen.add((text, sensitive))
                counts[kind] += 1
                query = dict(run=run, line=line, kind=kind, text=text, case_sensitive=sensitive)
                if kind != "timeout":
                    query["ocr_sha256"] = hashlib.sha256(event["result"].encode()).hexdigest()
                queries.append(query)
        if digest.hexdigest() != manifest["sha256"][trace.relative_to(root).as_posix()]:
            raise ValueError(f"Trace digest mismatch in {run}")
    return dict(id=case_id, repo=plan["cases"][case_id]["repo"], pr=source["url"],
                merge_base=source["merge_base"], head=source["head"], queries=queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round20", type=Path)
    root = parser.parse_args().round20
    manifest = json.loads((root / "manifest.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    cases = [extract(root, i, manifest, plan) for i in CASES]
    print(json.dumps(dict(benchmark=manifest["benchmark"], ocr=manifest["ocr"],
                          model=manifest["model"], cases=cases), indent=2))


if __name__ == "__main__":
    main()
