"""Replay one private historical gateway log as a child of run.py, without a model."""
import argparse
from collections import Counter
import hashlib
import http.client
import json
import os
from pathlib import Path
import re

FIELDS = ("side", "revision", "query", "file_patterns", "regex", "case_sensitive", "max_matches")


def replay(port, token, row):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = {k: row[k] for k in FIELDS}
        conn.request("POST", "/code_search", json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": "Bearer " + token,
        })
        reply = conn.getresponse()
        payload = json.loads(reply.read(1024 * 1024))
        if reply.status != row["status"]:
            return "status_changed"
        if reply.status != 200:
            return "same_error" if row["error"] == payload.get("error") else "error_changed"
        digest = hashlib.sha256(payload["text"].encode("utf-8")).hexdigest()
        return "same_text" if digest == row["sha256"] else "text_changed"
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        return "transport_or_format_error"
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    target = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/code_search",
                          os.environ.get("OCR_ZG_URL", ""))
    token = os.environ.get("OCR_ZG_TOKEN")
    if not target or not token:
        parser.error("Launch via run.py")
    counts, mismatches = Counter(), []
    with args.history.open(encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, 1):
            outcome = replay(int(target[1]), token, json.loads(line))
            counts[outcome] += 1
            if outcome not in ("same_text", "same_error"):
                mismatches.append(line_number)
    print(json.dumps(dict(counts=counts, changed_rows=mismatches)))
    return int(not counts or bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
