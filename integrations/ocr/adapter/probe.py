"""Call run.py's local gateway once per side and print only reply digests."""
import argparse
import hashlib
import http.client
import json
import os
import re


def probe(port, side, revision, args):
    request = dict(side=side, revision=revision, query=args.query,
                   file_patterns=args.pattern, case_sensitive=args.case_sensitive,
                   regex=args.regex, max_matches=100)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/code_search", json.dumps(request).encode(), {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OCR_ZG_TOKEN"],
        })
        response = conn.getresponse()
        data = json.loads(response.read(1024 * 1024))
        if response.status != 200 or not data.get("text"):
            return dict(status=response.status, ok=False)
        body = data["text"].encode()
        return dict(status=200, ok=True, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return dict(status=type(exc).__name__, ok=False)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True)
    parser.add_argument("--merge-base", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--pattern", action="append", default=[])
    parser.add_argument("--regex", action="store_true")
    parser.add_argument("--case-sensitive", action="store_true")
    args = parser.parse_args()
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/code_search",
                         os.environ.get("OCR_ZG_URL", ""))
    if not match or not os.environ.get("OCR_ZG_TOKEN"):
        parser.error("Use probe.py as a child of run.py")
    sides = {"new": args.head, "old": args.merge_base}
    rows = {side: probe(int(match[1]), side, rev, args) for side, rev in sides.items()}
    print(json.dumps(rows, sort_keys=True))
    return 0 if all(v["ok"] for v in rows.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
