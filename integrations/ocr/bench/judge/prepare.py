"""Get only the pinned public AACR v2.1 reference data, not any evaluation code."""
from pathlib import Path
import argparse
import json
import os
import random
import re
import urllib.request
from aacr_schema import ReferenceComment, ReviewInstance
from score import cases, sha, DATA, DATA_SHA, check

REV = "93c953cb5abf6bebe2c24871fd9a8000c865e84d"
URL = f"https://raw.githubusercontent.com/alibaba/aacr-bench/{REV}/dataset/v2.1/positive_samples.json"
RAW_SHA = "68a15f30e6c5be90ffd4a81444523221bf2972c584ea27a4794152de7993b4d1"


def convert(raw):
    check(sha(raw) == RAW_SHA, "AACR v2.1 dataset digest mismatch")
    rows = json.loads(raw)
    random.Random(42).shuffle(rows)
    for row in rows:
        repo = re.search(r"github\.com/([^/]+/[^/]+)/pull/", row['githubPrUrl'])[1]
        head = row["target_commit"]
        refs = [ReferenceComment(path=c["path"].strip(), text=c["note"].strip(),
                                 start_line=c.get("from_line"), end_line=c.get("to_line"),
                                 side=c.get("side"))
                for c in row.get("comments", []) if c.get("path") and (c.get("note") or "").strip()]
        sample = ReviewInstance(instance_id=repo.replace("/", "__") + "@" + head[:7], repo=repo,
                                base_commit=row["source_commit"], head_commit=head, reference_comments=refs)
        yield json.dumps(sample.to_dict(), ensure_ascii=False) + "\n"


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional local positive_samples.json at the pinned revision")
    opt = parser.parse_args()
    if not DATA.exists():
        if opt.input:
            raw = opt.input.read_bytes()
        else:
            with urllib.request.urlopen(URL, timeout=90) as stream:
                raw = stream.read(2 * 1024 * 1024)
        output = "".join(convert(raw)).encode()
        check(sha(output) == DATA_SHA, "AACR v2.1 conversion mismatch")
        DATA.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with DATA.open("xb") as f:
            f.write(output)
    data = cases()
    print("Verified AACR v2.1", len(data), "PRs", sum(len(x[2]) for x in data.values()), "references")
