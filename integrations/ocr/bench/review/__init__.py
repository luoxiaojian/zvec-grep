"""Reproduce the R22 OCR protocol with private, frozen group recommendations."""
import gzip
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time

MODEL = "qwen3.8-flash"
SETTINGS = ["--format", "json", "--audience", "agent", "--effort", "medium",
            "--concurrency", "8", "--timeout", "30", "--max-tools", "50"]
PROFILE = "f032bef1c4d71f203f8afca002d7b6261ea584c5c0b0ce8af96a2ad2243faad2"
CLOCK = re.compile(r"(?m)^Current time in the real world: \d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
FILE = re.compile(r'^<file path="([^"]+)"', re.M)
CASES = {}


def load_cases():
    path = Path(__file__).resolve().parents[4] / ".cache/ocr-r22/frozen.json"
    if not path.is_file():
        raise SystemExit("Copy the R22 private grouping file to .cache/ocr-r22/frozen.json")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() ==
            "cb8c4ae99249ef56d78114be3bc47b32cd88c01b6de9898816a2b2be3973cd89",
            "Frozen R22 data changed")
    CASES.update(json.loads(raw))
    return CASES


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value, ascii_only=True):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=ascii_only).encode()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def clean(x):
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k.lower() not in ("reasoning_content", "reasoningcontent")}
    return x


def record(path, obj):
    with gzip.open(path, "xt", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False)


def provider():
    default = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    url = os.environ.get("DASHSCOPE_BASE_URL", default).rstrip("/")
    m = re.fullmatch(r"https://((?:dashscope|ws-[a-z0-9-]+\.[a-z0-9-]+\.maas)\.aliyuncs\.com)/compatible-mode/v1", url)
    require(m, "Unexpected DashScope base URL")
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    require(key and not any(c.isspace() for c in key), "DASHSCOPE_API_KEY required")
    return m[1], key


def completion(calls):
    msg = dict(role="assistant", content="")
    if calls:
        msg["tool_calls"] = [
            dict(index=n, id="call_" + secrets.token_hex(6), type="function",
                 function=dict(name=name, arguments=args))
            for n, (name, args) in enumerate(calls)]
    else:
        msg["content"] = "Summary: Offline interface check.\n\nIssues\n\nNone."
    return dict(id="local", model=MODEL, object="chat.completion", created=int(time.time()),
                choices=[dict(index=0, message=msg, finish_reason="tool_calls" if calls else "stop")],
                usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12))


def probe_args(case):
    # Restrict synthetic probes to a file already in the review group.
    path = case["groups"][0]["files"][0]
    return dict(search_text="func" if path.endswith(".go") else "test", file_patterns=[path])


def mock(req, names, case):
    calls = []
    if "task_done" in names:
        if "code_search" in names and not any(m["role"] == "tool" for m in req["messages"]):
            calls = [("code_search", json.dumps(dict(probe_args(case), side=s))) for s in ("new", "old")]
        else:
            calls = [("task_done", "{}")]
    return completion(calls)


class Relay:
    def __init__(self, case, home, live):
        self.case, self.home, self.live = case, home, live
        self.endpoint, self.key = provider() if live else (None, None)
        self.replayed = False
        self.starts = {}
        self.errors = []
        self.lock = threading.Lock()
        self.token = secrets.token_hex(32)

    def prepare(self, q):
        require(q["model"] == MODEL and not q.get("stream") and q.get("n", 1) == 1
                and not q.get("enable_search") and not q.get("search_options"), "Unexpected model settings")
        names = [t["function"]["name"] for t in q.get("tools", [])]
        advice = self.case["advice"]
        if "submit_review_groups" in names:
            require(advice and not self.replayed and digest(q) == advice["request"],
                    "Unexpected grouping request or changed diff")
            self.replayed = True
            return completion([("submit_review_groups", advice["arguments"])])
        require(bool(advice) == self.replayed, "Grouping recommendation was not requested")
        msgs = q["messages"]
        if len(msgs) >= 2 and msgs[1]["role"] == "user" and isinstance(msgs[1].get("content"), str):
            msgs[1]["content"] = CLOCK.sub(self.case["clock"], msgs[1]["content"], count=1)
        if "code_search" in names:
            profile = [msgs[0]["content"], q.get("tools"), q["model"], q.get("max_completion_tokens")]
            require(digest(profile, False) == PROFILE, "R22 system prompt or tool profile drift")
            if len(msgs) == 2:
                text = msgs[1]["content"]
                group = digest(sorted(FILE.findall(text.split("</review_files>", 1)[0])))
                require(self.case["clock"] in text and group in self.case["starts"], "Changed review group")
                if group not in self.starts:
                    require(digest(q) == self.case["starts"][group], "First main request differs from R22")
                    self.starts[group] = digest(q)
        if not self.live:
            return mock(q, names, self.case)
        return None

    def model(self, q, ref):
        with self.lock:
            require(not self.errors, "Review stopped after a relay error")
            response = self.prepare(q)
        record(ref.with_suffix(".request.json.gz"), q)
        if response is not None:
            if any(t["function"]["name"] == "submit_review_groups" for t in q.get("tools", [])):
                write(ref.with_suffix(".replayed.json"), dict(source="R18/zg", request=digest(q)))
            record(ref.with_suffix(".response.json.gz"), response)
            return 200, json.dumps(response).encode()
        require(self.live, "Offline relay cannot contact a model")
        start = time.monotonic()
        conn = http.client.HTTPSConnection(self.endpoint, timeout=15)
        try:
            conn.connect()
            conn.sock.settimeout(300)
            conn.request("POST", "/compatible-mode/v1/chat/completions",
                         json.dumps(q, ensure_ascii=False, separators=(",", ":")).encode(),
                         {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            reply = conn.getresponse()
            raw = reply.read().replace(self.key.encode(), b"[redacted]")
        finally:
            conn.close()
        if reply.status != 200:
            try:
                code = json.loads(raw)["error"]["code"]
            except (ValueError, TypeError, KeyError):
                code = None
            write(ref.with_suffix(".provider-error.json"), dict(status=reply.status, code=code))
            return reply.status, raw
        data = json.loads(raw)
        require(data.get("model") == MODEL, "Unexpected provider model")
        record(ref.with_suffix(".response.json.gz"), data)
        write(ref.with_suffix(".usage.json"),
              dict(model=MODEL, usage=data.get("usage"), seconds=time.monotonic() - start))
        return 200, raw

    def __enter__(self):
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions" or not secrets.compare_digest(
                        self.headers.get("Authorization", "").encode(), ("Bearer " + relay.token).encode()):
                    self.send_error(403)
                    return
                ref = relay.home / f"review-{time.time_ns()}-{secrets.token_hex(5)}"
                try:
                    count = int(self.headers["Content-Length"])
                    require(0 < count <= 128 * 1024 * 1024, "Invalid request size")
                    status, raw = relay.model(json.loads(self.rfile.read(count)), ref)
                except Exception as exc:
                    info = str(exc) if type(exc) is ValueError else type(exc).__name__
                    info = info.replace(relay.key or "[offline]", "[redacted]").replace(relay.token, "[redacted]")
                    with relay.lock:
                        relay.errors.append(info[:300])
                    write(ref.with_suffix(".error.json"), {"message": info[:300]})
                    status, raw = 400, b'{"error":{"message":"Local OCR relay error"}}'
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

        class Server(ThreadingHTTPServer):
            daemon_threads = False
            request_queue_size = 64

        self.s = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.s.serve_forever, args=(.05,), daemon=True)
        self.thread.start()
        return {"OCR_LLM_MODEL": MODEL, "OCR_LLM_PROTOCOL": "openai", "OCR_USE_ANTHROPIC": "false",
                "OCR_LLM_TOKEN": self.token, "OCR_LLM_URL": f"http://127.0.0.1:{self.s.server_port}/v1"}

    def __exit__(self, *args):
        self.s.shutdown()
        self.thread.join()
        self.s.server_close()


def run_review(*, case_id, repo, ocr, out, search_env=None, live=False):
    """Launch a single fresh OCR review. Outputs are private. Mock mode is the default."""
    require(type(live) is bool, "live must be True or False")
    case = CASES[case_id]
    repo, ocr = Path(repo).resolve(strict=True), Path(ocr).resolve(strict=True)
    out = Path(out).resolve()
    require(not out.is_relative_to(repo), "Keep review output outside the checkout")
    if search_env is not None:
        require(set(search_env) == {"OCR_ZG_URL", "OCR_ZG_TOKEN"} and search_env["OCR_ZG_TOKEN"] and
                re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}/code_search", search_env["OCR_ZG_URL"]),
                "Invalid local search gateway")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not any((out / x).exists() for x in ("review", "command.json", "controlled.json", "review.json")),
            "Use a new review output directory")
    home = out / "review"
    home.mkdir(mode=0o700)
    tmp = home / "tmp"
    tmp.mkdir(mode=0o700)
    env = dict(PATH=os.environ["PATH"], HOME=str(home), LANG="en_US.UTF-8",
               GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="file",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_REPLACE_OBJECTS="1",
               NO_PROXY="127.0.0.1,localhost", TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp))
    if search_env:
        env.update(search_env)

    def git(*args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
            *args], cwd=repo, env=env, text=True, stdin=subprocess.DEVNULL).strip()

    require(git("rev-parse", "HEAD") == case["head"] and
            git("merge-base", case["base"], case["head"]) == case["merge_base"] and
            not git("status", "--porcelain", "--ignore-submodules=all"), "Wrong or dirty review checkout")
    relay = Relay(case, home, live)
    cmd = [str(ocr), "review", "--repo", str(repo), "--from", case["base"], "--to", case["head"], *SETTINGS]
    with ocr.open("rb") as f:
        binary = hashlib.file_digest(f, "sha256").hexdigest()
    write(out / "command.json", dict(case=case_id, model=MODEL, binary=binary, live=live, settings=SETTINGS,
                                    head=case["head"], base=case["base"], merge_base=case["merge_base"],
                                    endpoint=relay.endpoint, search="gateway" if search_env else "git-grep"))
    with relay as llm:
        p = subprocess.run(cmd, cwd=repo, env={**env, **llm}, capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=3900)
    for name in ("stdout", "stderr"):
        blob = getattr(p, name).replace(relay.token.encode(), b"[redacted]")
        if search_env:
            blob = blob.replace(search_env["OCR_ZG_TOKEN"].encode(), b"[redacted]")
        (home / name).write_bytes(blob)
    if relay.errors:
        raise RuntimeError(relay.errors[0])
    if p.returncode != 0:
        raise RuntimeError(f"OCR failed with status {p.returncode}, inspect {home}")
    result = clean(json.loads((home / "stdout").read_bytes()))
    require(result["status"] == "complete" and result["groups"] == case["groups"], "Incomplete review or group drift")
    require(relay.starts == case["starts"] and relay.replayed == bool(case["advice"]), "Missing R22 starts")
    source = result["manifest"]["input"]
    require(source["resolved_head"] == case["head"] and source["resolved_base"] == case["merge_base"],
            "Wrong resolved Git range")
    if not live:
        calls = result["tool_calls"]
        require(calls["by_tool"].get("code_search", 0) >= 2 and not calls["failure"], "Offline search failed")
    write(out / "controlled.json", dict(groups=digest(result["groups"]), starts=relay.starts,
                                        main=PROFILE, replayed=relay.replayed, live=live))
    write(out / "review.json", result)
    return result
