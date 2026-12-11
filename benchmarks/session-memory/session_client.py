"""OmniMemEval memory clients for an isolated conversation workspace."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

EMBEDDING = "local/potion-retrieval-32m"
HEADER = re.compile(r"#([1-9]\d*) (s\d+-m\d+\.txt):([1-9]\d*)-([1-9]\d*)")


def parse_hits(output, limit):
    """Keep native ranks, including multiple chunks of one message."""
    if output.strip() == "No matches.":
        return []
    hits = []
    for line in output.split("\n"):
        if not line or line.startswith("  "):
            continue
        match = HEADER.fullmatch(line)
        if not match or int(match[1]) != len(hits) + 1 or int(match[3]) > int(match[4]):
            raise ValueError(f"Unexpected zg hit header: {line[:120]!r}")
        hits.append(match[2])
    if not 0 < len(hits) <= limit:
        raise ValueError(f"Invalid zg hit count: {len(hits)}")
    return hits


def render(message):
    # Both LoCoMo speakers already have a name prefix. LME provides only roles.
    content = message["content"]
    speaker = message.get("name") or message["role"]
    if not content.startswith(f"{speaker}:"):
        content = f"{speaker}: {content}"
    if message.get("caption"):
        content += f" [image: {message['caption']}]"
    stamp = message.get("chat_time")
    return f"[{stamp}] {content}" if stamp else content


class RecentClient:
    """Use the final K messages in dataset order. Ingest and search run separately."""

    def __init__(self):
        self.root = Path(os.environ["ZG_SESSION_DIR"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def _store(self, user_id):
        return self.root / "stores" / hashlib.sha256(user_id.encode()).hexdigest()

    def add(self, messages, user_id, *, session_key):
        # The pinned runners pass session_N or <user>_lme_exper_session_N.
        match = re.search(r"(?:^|_)session_(\d+)$", session_key)
        if not match:
            raise ValueError("Expected a numbered session key")
        store = self._store(user_id)
        corpus = store / "messages"
        corpus.mkdir(parents=True, exist_ok=True)
        (store / "indexed").unlink(missing_ok=True)
        for i, message in enumerate(messages):
            path = corpus / f"s{int(match[1]):06d}-m{i:06d}.txt"
            data = render(message).encode()
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Conflicting message at {path.name}")
            path.write_bytes(data)

    def delete(self, user_id):
        store = self._store(user_id)
        if store.exists():
            shutil.rmtree(store)

    def _retrieve(self, corpus, query, top_k):
        return sorted(p.name for p in corpus.glob("*.txt"))[-top_k:], 0

    def search(self, query, user_id, top_k):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        corpus = self._store(user_id) / "messages"
        if not corpus.is_dir():
            raise RuntimeError("Missing conversation store")
        started = time.monotonic()
        hits, build_s = self._retrieve(corpus, query, top_k)
        # Fetch complete records from the original files, never trust a preview.
        selected = list(dict.fromkeys(hits))
        result = "\n".join((corpus / name).read_bytes().decode() for name in selected)
        trace = dict(user_id=user_id, query=query, native_hits=hits, selected=selected,
                     build_s=build_s, total_s=time.monotonic() - started)
        self._trace("retrieval", trace)
        return result

    def _trace(self, name, trace):
        with self.lock, (self.root / f"{name}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")


class ZgClient(RecentClient):
    def add(self, messages, user_id, *, session_key):
        store = self._store(user_id)
        workspace = store / "history"
        # LoCoMo's session_N is a complete session snapshot. LongMemEval uses
        # <user>_lme_exper_session_N. Reopen persisted stores in their original format.
        session_no = re.fullmatch(r"session_(\d+)", session_key)
        if (store / "messages").is_dir() or (not workspace.is_dir() and not session_no):
            return super().add(messages, user_id, session_key=session_key)
        if not session_no:
            raise ValueError("Expected a LoCoMo session key in a session-block store")
        session = f"s{int(session_no[1]):06d}"
        turns = []
        for i, msg in enumerate(messages):
            speaker = msg.get("name") or msg["role"]
            turn = dict(id=f"{session}-m{i:06d}", speaker=speaker, text=msg["content"])
            if msg.get("caption"):
                turn["caption"] = msg["caption"]
            turns.append(turn)
        payload = dict(scope=store.name, session_instance=session, turns=turns)
        stamps = {msg.get("chat_time") for msg in messages}
        if len(stamps) > 1:
            raise ValueError("LoCoMo session has inconsistent source timestamps")
        if stamps and (stamp := stamps.pop()):
            recorded = dict(literal=stamp, origin="session", precision="minute")
            try:
                date = datetime.fromisoformat(stamp)
            except ValueError:
                date = None
            if date is not None and date.utcoffset() is not None:
                recorded["normalized_unix_ms"] = int(date.timestamp() * 1000)
            payload["recorded_time"] = recorded
        workspace.mkdir(parents=True, exist_ok=True)
        receipt = self._history(workspace, "apply-session", payload)
        self._trace("ingestion", dict(user_id=user_id, session=session, request=payload, receipt=receipt))

    def search(self, query, user_id, top_k):
        store = self._store(user_id)
        workspace = store / "history"
        if not workspace.is_dir():
            return super().search(query, user_id, top_k)
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        started = time.monotonic()
        # OmniMemEval limits the number of records. The native API also takes a
        # byte ceiling, so use the largest string size on this host at both stages.
        ranked = self._history(workspace, "search", dict(
            scope=store.name, query=query, mode="hybrid", embedding=EMBEDDING,
            vector_projection="attributed", fusion="min_max", vector_reserve=0,
            limit=top_k, candidate_limit=max(100, top_k), max_bytes=sys.maxsize))
        seeds = [hit["evidence"] for hit in ranked["hits"]]
        delivered = self._history(workspace, "context", dict(
            scope=store.name, snapshot=ranked["snapshot"], seeds=seeds, max_bytes=sys.maxsize))
        self._trace("retrieval", dict(user_id=user_id, query=query, granularity="session",
                    search=ranked, delivery=delivered, total_s=time.monotonic() - started))
        return delivered["context"]

    def _history(self, workspace, action, payload):
        result = self._run(workspace, "--history", action, "--root", str(workspace),
                           payload=payload)
        return json.loads(result.stdout)

    def _run(self, corpus, *args, payload=None):
        # Avoid inheriting model credentials or the user's zg configuration.
        env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG") if k in os.environ}
        env["ZVEC_GREP_HOME"] = os.environ["ZG_BENCH_HOME"]
        command = [os.environ["ZG_BIN"], *args, "--mode", "direct"]
        if payload is None:
            command += ["--color", "never"]
        result = subprocess.run(command, cwd=corpus, env=env,
                                stdin=subprocess.DEVNULL if payload is None else None,
                                input=None if payload is None else json.dumps(payload, ensure_ascii=False),
                                capture_output=True, encoding="utf-8", timeout=600)
        if result.returncode:
            raise RuntimeError(f"zg exited {result.returncode}: {result.stderr[-1500:]}")
        return result

    def _retrieve(self, corpus, query, top_k):
        # One writer per conversation. LoCoMo can schedule questions concurrently.
        build_s = 0
        marker = corpus.parent / "indexed"
        with self.lock:
            if not marker.exists():
                started = time.monotonic()
                result = self._run(corpus, "--index", "--embedding", EMBEDDING,
                                   "--debug", "--no-ignore", "--glob", "*.txt")
                stats = next((json.loads(line.removeprefix("Index diagnostics: "))
                              for line in result.stderr.splitlines()
                              if line.startswith("Index diagnostics: ")), None)
                expected = len(list(corpus.glob("*.txt")))
                if (not stats or not expected or stats["files_failed"] or stats.get("files_pending")
                        or stats["files_scanned"] != expected or any(stats["skipped_counts"].values())):
                    raise RuntimeError(f"Incomplete zg index for {expected} messages: {stats}")
                marker.write_text(json.dumps(stats), encoding="utf-8")
                build_s = time.monotonic() - started
        result = self._run(corpus, "--refresh", "off", "--preview", "short",
                           "--limit", str(top_k), f"--hybrid={query}")
        return parse_hits(result.stdout, top_k), build_s
