"""Private, stateless R22 OCR HTTP adapter and ZG v3 MCP transport."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess as sp
import threading
import time
import uuid


HOST = "127.0.0.1"
TOOL = "zvec_grep_code_search"
VERSION = "2026-07-28"  # zg-cli/tests/server_lifecycle/mcp_parity.rs
LIMIT = 1024 * 1024
TIMEOUT = 9  # OCR gives the whole request 10 seconds.
SIDES = {"old": "merge_base", "new": "head"}


class Failure(Exception):
    """An error safe to return to OCR and include in traces."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _arguments(body, desc):
    if not isinstance(body, dict) or body.keys() - {
            "side", "revision", "query", "file_patterns", "regex", "case_sensitive", "max_matches"}:
        raise Failure(400, "Invalid code_search arguments")
    side = body.get("side")
    if not isinstance(side, str) or side not in SIDES or body.get("revision") != desc[SIDES[side]]:
        raise Failure(400, "Search revision does not match the selected side")
    query = body.get("query")
    patterns = body.get("file_patterns", [])
    case, regex = body.get("case_sensitive", False), body.get("regex", False)
    limit = body.get("max_matches", 100)
    if (not isinstance(query, str) or not query.strip() or len(query) > 1024 or "\0" in query
            or not isinstance(patterns, list) or type(limit) is not int or not 1 <= limit <= 120
            or type(case) is not bool or type(regex) is not bool):
        raise Failure(400, "Invalid query, search options or match count")
    for pattern in patterns:
        if not isinstance(pattern, str) or "\0" in pattern:
            raise Failure(400, "Invalid file pattern")
        path = re.sub(r"^(?:\:\(exclude\)|:!|!)", "", pattern.strip()).replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if path.startswith("/") or ".." in path.split("/"):
            raise Failure(400, "Use workspace-relative file patterns")
    return side, dict(query=query, file_patterns=patterns, case_sensitive=case, regex=regex,
                      max_matches=limit)


def _rpc(port, token, method, request_id, **params):
    """Use the pinned zg branch's stateless JSON-RPC transport with no HTTP proxy."""
    params["_meta"] = {"io.modelcontextprotocol/protocolVersion": VERSION,
                       "io.modelcontextprotocol/clientCapabilities": {},
                       "io.modelcontextprotocol/clientInfo": {"name": "ocr-zg-v3", "version": "1"}}
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "MCP-Protocol-Version": VERSION, "Mcp-Method": method,
               "Authorization": "Bearer " + token, "Connection": "close"}
    if "name" in params:
        headers["Mcp-Name"] = params["name"]
    payload = dict(jsonrpc="2.0", id=request_id, method=method, params=params)
    conn = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT)
    try:
        conn.request("POST", "/mcp", json.dumps(payload).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise Failure(502, "Local zg rejected the MCP request")
        remaining = LIMIT
        while remaining > 0:
            line = response.readline(remaining + 1)
            if not line or len(line) > remaining:
                break
            remaining -= len(line)
            data = line.strip().removeprefix(b"data:").strip()
            if data.startswith(b"{"):
                item = json.loads(data)
                if item.get("id") == request_id:
                    if "error" in item or item.get("result", {}).get("isError"):
                        raise Failure(502, "Local zg failed to execute the request")
                    return item["result"]
        raise Failure(502, "Missing or oversized MCP reply")
    finally:
        conn.close()


@contextmanager
def _daemon(paths, work):
    root, home, binary = (Path(paths[key]) for key in ("root", "home", "zg"))
    work.mkdir(mode=0o700)
    token = secrets.token_hex(32)
    key = work / "bearer"
    with open(key, "x", encoding="ascii", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(token)
    state = work / "runtime"
    env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8", HOME=str(home),
               ZVEC_GREP_HOME=str(state), ZVEC_GREP_MODEL_CACHE=str(work / "models"),
               TMPDIR=str(work), TMP=str(work), TEMP=str(work), HF_HUB_OFFLINE="1",
               GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file",
               GIT_LFS_SKIP_SMUDGE="1", GIT_NO_REPLACE_OBJECTS="1")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    listen = f"{HOST}:{port}"
    cmd = [binary, "--server", "run", "--listen", listen, "--mcp-toolset", "full",
           "--token-file", key]
    with sp.Popen(cmd, cwd=work, env=env, stdin=sp.DEVNULL, stdout=sp.DEVNULL,
                  stderr=sp.DEVNULL) as proc:
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Private zg process exited during startup ({proc.returncode})")
                time.sleep(.08)
                try:
                    record = json.loads((state / "daemon/instance.lock").read_bytes())
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
                if (record["pid"] != proc.pid or record["listen"] != listen
                        or record["mcpToolset"] != "full"):
                    raise RuntimeError("Wrong local zg process")
                if record["ready"]:
                    break
            else:
                raise TimeoutError("Private zg startup timed out")
            names = {t["name"] for t in _rpc(port, token, "tools/list", 1)["tools"]}
            if TOOL not in names:
                raise RuntimeError(f"Local zg does not provide {TOOL}")

            def search(call_id, args):
                if proc.poll() is not None:
                    raise Failure(503, "Local zg exited")
                result = _rpc(port, token, "tools/call", call_id, name=TOOL,
                              arguments=dict(root=str(root), **args))
                text = "\n".join(x["text"] for x in result["content"] if x["type"] == "text")
                if not text:
                    raise Failure(502, "Empty MCP reply")
                return text

            yield search
        finally:
            # Only signal the process created here, never a shared user daemon.
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=8)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _summary(text):
    raw = text.encode("utf-8")
    files = len(re.findall(r"^File: ", text, re.M))
    definition = "[Indexed Definition]" in text
    if files:
        hit = "matches"
    elif definition:
        hit = "definition"
    elif "[Closest indexed symbol definitions]" in text:
        hit = "suggestions"
    else:
        hit = "no_matches"
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), hit=hit, files=files,
                definition=definition, callers="[Resolved Production Callers (call graph)]" in text,
                enclosing=len(re.findall(r"^\[in ", text, re.M)))


class _Server(ThreadingHTTPServer):
    # Join active requests before shutting down either MCP or deleting its files.
    daemon_threads = False
    request_queue_size = 32


def _handler(desc, backends, token, log, binary_sha):
    lock = threading.Lock()

    class Gateway(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, *_):
            pass

        def reply(self, status, data):
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # OCR may already have timed out.

        def do_POST(self):
            if self.path != "/code_search" or self.headers.get("Host") != f"{HOST}:{self.server.server_port}":
                return self.reply(404, b'{"error":"Unknown endpoint"}')
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1 or not secrets.compare_digest(auth[0].encode(), b"Bearer " + token.encode()):
                return self.reply(401, b'{"error":"Unauthorized"}')
            start = time.monotonic()
            row = dict(v=1, id=desc["id"], call_id=uuid.uuid4().hex, tool=TOOL, zg_sha256=binary_sha,
                       time=datetime.now(timezone.utc).isoformat(), side=None, revision=None)
            try:
                sizes = self.headers.get_all("Content-Length", [])
                if (len(sizes) != 1 or not re.fullmatch("[0-9]{1,7}", sizes[0])
                        or not 0 < int(sizes[0]) <= LIMIT or "Transfer-Encoding" in self.headers
                        or self.headers.get_content_type() != "application/json"):
                    raise Failure(400, "Expected a bounded JSON request")
                try:
                    body = json.loads(self.rfile.read(int(sizes[0])))
                except (ValueError, RecursionError):
                    raise Failure(400, "Invalid JSON") from None
                side, args = _arguments(body, desc)
                row.update(side=side, revision=desc[SIDES[side]], **args)
                text = backends[side](row["call_id"], args)
                payload = json.dumps({"text": text}, ensure_ascii=False).encode()
                if len(payload) > LIMIT:
                    raise Failure(502, "Oversized search response")
                row.update(status=200, error=None, **_summary(text))
            except Exception as exc:
                if isinstance(exc, (socket.timeout, TimeoutError)):
                    exc = Failure(504, "Local zg search timed out")
                elif not isinstance(exc, Failure):
                    exc = Failure(502, "Local zg request failed")
                row.update(status=exc.status, error=str(exc), hit="error", bytes=0, sha256=None,
                           files=0, definition=False, callers=False, enclosing=0)
                payload = json.dumps({"error": str(exc)}).encode()
            row["elapsed_ms"] = round((time.monotonic() - start) * 1000, 3)
            with lock:
                log.write(json.dumps(row, separators=(",", ":")) + "\n")
                log.flush()
            self.reply(row["status"], payload)

    return Gateway
