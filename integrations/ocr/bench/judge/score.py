"""AACR-Bench 2.1 file-level scoring for one OCR CLI JSON. Offline unless --live."""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from copy import deepcopy
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

import file_level as judge
from aacr_schema import load_instances

HERE = Path(__file__).resolve().parent
MODEL = "qwen3.8-max"
DATA = HERE.parents[3] / ".cache/ocr-r22/aacr_bench_v2_1.jsonl"
DATA_SHA = "9a875d8faaf03c04a2e206c81a578cb60a919b4b645a21fe8a9803972d54fca0"
RANGES_SHA = "83b5cf41f62935dfd0a07664afb246e3ec3ef3c902d425abd4508502a83e2bf0"
DEFAULT = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True).encode())


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    """Publish only complete JSON records. Never replace previous results."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())
    try:
        os.link(stream.name, path)
    finally:
        Path(stream.name).unlink()


def cases():
    check(DATA.is_file() and sha(DATA.read_bytes()) == DATA_SHA, "Run judge/prepare.py to verify AACR")
    ranges = {c["head"]: c["merge_base"] for c in read(HERE.parents[1] / "snapshots.json")["cases"]}
    result, audit = {}, {}
    for item in load_instances(DATA):
        refs = judge.build_reference_comments(item)
        base = ranges[item.head_commit]
        audit[item.instance_id] = [base, digest(refs)]
        result[item.instance_id] = (item.head_commit, base, refs)
    check(digest(audit) == RANGES_SHA, "Reference conversion or Git range mismatch")
    check(len(result) == 148 and sum(len(x[-1]) for x in result.values()) == 863, "Wrong dataset")
    return result


def inputs(folder, case):
    raw = (folder / "review.json").read_bytes()
    review = json.loads(raw)
    source = review["manifest"]["input"]
    check((source["resolved_head"], source["resolved_base"]) == case[:2],
          "OCR head or merge base mismatch")
    check(review["status"] == "complete" and review["llm"]["model"] == "qwen3.8-flash",
          "Expected a complete Flash review")
    gen = judge.build_target_comments_from_ocr({"review": review})
    check(len(gen) == len(review.get("comments") or []) and
          all(judge._normalize_path(c["path"]) and judge._strip_thinking_tags(c["note"])
              for c in gen), "Malformed OCR comments")
    return sha(raw), gen


def parsed(reason, refs):
    # Transport failures and malformed responses must never count as zero.
    check(reason and not reason.startswith(("评估过程出错", "[mock]")) and
          re.search(r"\[[\d,\s]*\]", reason), "Missing answer array")
    # AACR itself discards out-of-range local indices, including vLLM #19756.
    return judge.parse_response(reason, refs)


def endpoint():
    token = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    url = os.environ.get("DASHSCOPE_BASE_URL", DEFAULT).rstrip("/")
    check(token, "Need DASHSCOPE_API_KEY for new verdicts")
    check(re.fullmatch(r"https://(?:dashscope|ws-[a-z0-9-]+\.[a-z0-9-]+\.maas)\.aliyuncs\.com/compatible-mode/v1", url),
          "Unexpected DashScope endpoint")
    return urlsplit(url), token


def request(params):
    target, token = endpoint()
    payload = dict(params)
    payload.update(payload.pop("extra_body"))
    conn = http.client.HTTPSConnection(target.hostname, timeout=15)
    try:
        conn.connect()
        conn.sock.settimeout(300)
        conn.request("POST", target.path + "/chat/completions", json.dumps(payload).encode(),
                     {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            if response.status == 429 or response.status >= 500:
                raise OSError(f"Judge HTTP {response.status}")
            raise RuntimeError(f"Judge HTTP {response.status}")
        data = json.loads(response.read(8 * 1024 * 1024))
    finally:
        conn.close()
    check(data.get("model") == MODEL, "Judge model mismatch")
    choice = data["choices"][0]
    check(choice["finish_reason"] == "stop", "Incomplete Max response")
    reason = (choice["message"]["content"] or "").strip()
    return reason, data.get("usage") or {}


async def fetch(params, refs, info):
    for attempt in range(1, 6):
        try:
            reason, usage = await asyncio.to_thread(request, params)
            parsed(reason, refs)
            return dict(info, reason=reason, reason_sha256=sha(reason.encode()), usage=usage,
                        finish="stop", attempt=attempt)
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError) as exc:
            if attempt == 5 or not os.environ.get("DASHSCOPE_API_KEY", "").strip():
                raise RuntimeError(f"Invalid or unavailable judgment, slot {info['generated_index']} "
                                   f"({type(exc).__name__})") from None
            await asyncio.sleep(min(20, 2 ** attempt))


async def grade(folder, case, live=False):
    review_sha, generated = inputs(folder, case)
    refs = deepcopy(case[2])
    ledger = {}
    grouped = defaultdict(list)
    slots = defaultdict(deque)
    for i, gen in enumerate(generated):
        path = judge._normalize_path(gen["path"])
        lines = f"{gen['from_line']}-{gen['to_line']}" if gen["from_line"] and gen["to_line"] else "?"
        grouped[path].append(i)
        slots[path, lines, judge._strip_thinking_tags(gen["note"])].append(i)
    order = [i for ids in grouped.values() for i in ids]
    sem = asyncio.Semaphore(4)
    failed = []
    if live:
        endpoint()
        for saved in (folder / "score-cache" / MODEL).glob("*.json"):
            record = read(saved)
            idx = record["generated_index"]
            check(type(idx) is int and 0 <= idx < len(generated) and
                  saved.name == f"{idx:04d}.json" and record["run"] == folder.name and
                  record["review_sha256"] == review_sha and record["model"] == MODEL,
                  "Refusing to mix a prior run with new verdicts")

    async def match(note, lines, notes, ranges, path):
        i = slots[path, lines, note].popleft()
        params = judge.request_params(note, lines, notes, ranges, path)
        check(params["model"] == MODEL, "Changed request model")
        info = dict(run=folder.name, model=MODEL, generated_index=i, review_sha256=review_sha,
                    request_sha256=digest(params), messages_sha256=digest(params["messages"]))
        slot = folder / "score-cache" / MODEL / f"{i:04d}.json"
        if slot.is_file():
            record = read(slot)
        else:
            check(live, f"Cache incomplete at slot {i}")
            async with sem:
                # Let in-flight successes reach disk on other slots before exiting.
                if failed or (folder / "STOP").exists():
                    failed.append("stopped")
                    return dict(matched=[], reason="")
                try:
                    record = await fetch(params, notes, info)
                    save(slot, record)
                except Exception as exc:
                    failed.append(f"slot {i}: {type(exc).__name__}")
                    return dict(matched=[], reason="")
        check(all(record[k] == v for k, v in info.items()) and
              record["finish"] == "stop" and sha(record["reason"].encode()) == record["reason_sha256"],
              f"Stale or damaged judge cache at slot {i}")
        ledger[i] = record
        return parsed(record["reason"], notes)

    covered, valid, matches = await judge.evaluate_file_level_semantics(refs, generated, match)
    if failed:
        raise RuntimeError(f"Scoring incomplete ({failed[0]}). Completed verdicts saved.")
    paths = {judge._normalize_path(x["path"]) for x in refs}
    check(set(ledger) == {i for p in paths for i in grouped[p]}, "Judge slot mismatch")
    requests, usage = [], Counter()
    for i, row in sorted(ledger.items()):
        requests.append({k: row[k] for k in ("generated_index", "request_sha256",
                                             "messages_sha256", "reason_sha256")})
        usage.update({k: v for k, v in (row["usage"] or {}).items() if type(v) is int})
    check(sha((folder / "review.json").read_bytes()) == review_sha, "Review changed")
    return dict(reference=refs, generated=generated, matches=matches, covered=covered,
                valid=valid, expected=len(refs), comments=len(generated), model=MODEL,
                review_sha256=review_sha, reference_sha256=digest(case[2]),
                match_to_generated=order, calls=len(requests), usage=dict(sorted(usage.items())),
                requests=requests)


def run(folder, case, live):
    target = folder / "judge.json"
    with (folder / "review.json").open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            result = asyncio.run(grade(folder, case))
            check(result == read(target), "Stored score disagrees with offline replay")
            state = "verified"
        elif not live:
            _, gen = inputs(folder, case)
            return dict(state="ready", expected=len(case[2]), comments=len(gen))
        else:
            result = asyncio.run(grade(folder, case, True))
            check(result == asyncio.run(grade(folder, case)), "Judge replay mismatch")
            save(target, result)
            state = "scored"
    return dict(state=state, **{k: result[k] for k in ("valid", "comments", "covered", "expected", "calls")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    data = cases()
    check(args.case in data, "Unknown PR")
    result = run(args.run.resolve(strict=True), data[args.case], args.live)
    print(json.dumps(dict(case=args.case, model=MODEL, **result)))


if __name__ == "__main__":
    main()
