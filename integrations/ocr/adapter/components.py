"""Side-isolated command workers behind the unchanged, authenticated OCR client."""
import hashlib
import json
import os
from pathlib import Path
import re
import select
import subprocess
import threading
import time

if __package__:
    from .compose import compose
    from . import gateway
else:
    from compose import compose
    import gateway


class Search:
    """One stdio stream per snapshot. Keep a query's commands together."""
    def __init__(self, paths):
        self.root, home = Path(paths["root"]), Path(paths["home"])
        self.worker = Path(paths["worker"])
        self.worker_hash = paths["worker_sha256"]
        self.env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8", HOME=str(home),
                        ZVEC_GREP_HOME=str(home / "zg"), ZVEC_GREP_MODEL_CACHE=str(home / "models"),
                        TMPDIR=str(home), TMP=str(home), TEMP=str(home), HF_HUB_OFFLINE="1",
                        GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0",
                        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file",
                        GIT_LFS_SKIP_SMUDGE="1", GIT_NO_REPLACE_OBJECTS="1")
        self.lock = threading.Lock()
        self.detail = threading.local()
        self.proc = None

    @property
    def last(self):
        return self.detail.trace

    def close(self):
        if self.proc is not None:
            proc, self.proc = self.proc, None
            proc.stdin.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()

    def _rpc(self, data, deadline):
        if self.proc is None:
            self.proc = subprocess.Popen([self.worker, self.root], cwd=self.env["HOME"], env=self.env,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, bufsize=0)
            os.set_blocking(self.proc.stdin.fileno(), False)
        proc = self.proc
        pending = memoryview(json.dumps(data, ensure_ascii=False).encode() + b"\n")
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [proc.stdin], [], remaining)[1]:
                raise TimeoutError
            try:
                pending = pending[os.write(proc.stdin.fileno(), pending):]
            except BlockingIOError:
                continue
        buf = bytearray()
        while not buf.endswith(b"\n"):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                raise TimeoutError
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk or len(buf) + len(chunk) > 8 * gateway.LIMIT:
                raise OSError("Invalid component response")
            buf.extend(chunk)
        return json.loads(buf)

    def __call__(self, call_id, args):
        try:
            result = self._search(call_id, args)
            self.last.update(raw_sha256=hashlib.sha256(result.encode()).hexdigest(),
                             raw_chars=len(result), shown_edge_kinds=[], optional_chars=0,
                             supplement=None, optional_failed=[])
            return result
        finally:
            self.last.update(worker_sha256=self.worker_hash,
                             exact_error="rg" in self.last["failed"],
                             graph_error=any(op != "rg" for op in self.last["failed"]))

    def _search(self, call_id, args):
        self.detail.trace = trace = dict(commands=[], edge_kinds=[], failed=[])
        self.detail.key = call_id
        deadline = time.monotonic() + gateway.TIMEOUT
        for raw in args["file_patterns"]:
            path = re.sub(r"^(?:\:\(exclude\)|:!|!)", "", raw.strip().replace("\\", "/"))
            if not (self.root / path).resolve().is_relative_to(self.root):
                raise gateway.Failure(400, "Use workspace-relative file patterns")

        def command(op, **params):
            trace["commands"].append(op)
            data = self._rpc(dict(op=op, **params), deadline)
            if data is None:
                trace["failed"].append(op)
                if len(trace["commands"]) == 1:
                    raise gateway.Failure(502, "Local zg failed to execute the request")
                return {}
            trace["edge_kinds"].extend(data.get("kinds", []))
            return data

        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise gateway.Failure(504, "Local zg search timed out")
        try:
            return compose(command, args)
        except TimeoutError:
            self.close()
            raise gateway.Failure(504, "Local zg search timed out") from None
        except (OSError, ValueError):
            self.close()
            raise gateway.Failure(502, "Local zg request failed") from None
        finally:
            self.lock.release()


class ComponentLog:
    def __init__(self, stream, backends):
        self.stream, self.backends = stream, backends

    def write(self, line):
        row = json.loads(line)
        row.update(arm="combo_aligned", tool="code_search", variant="r21")
        search = self.backends.get(row["side"])
        if search and getattr(search.detail, "key", None) == row["call_id"]:
            row.update(search.last)
        self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def flush(self):
        self.stream.flush()
