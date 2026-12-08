"""Import only historical search records from pinned cachly public releases."""

import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

BASE = "https://github.com/cachly-dev/OmniMemEval/releases/download"
RELEASES = {
    "lme": (
        f"{BASE}/cachly-lme-results-20261114-r2/cachly-omnimemeval-lme-20261114-r2.tar.gz",
        "b5d38522756227f87b634672a4de9dcede8343a4ad4076aa04dbe78463124a85",
    ),
    "locomo": (
        f"{BASE}/cachly-locomo-results-20261030/cachly-omnimemeval-locomo-20261030.tar.gz",
        "fae88340204ed2a2986252d27bc2f4875b310b4bd05248cce44b695f74cf5045",
    ),
}
# The entire input history must match, even if the question text is unchanged.
DATA_SHA256 = {
    "lme": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "locomo": "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
}


def _verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def prepare_archive(suite, cache_dir):
    """Download once. A partial or corrupt release must never become usable."""
    url, expected = RELEASES[suite]
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / url.rsplit("/", 1)[1]
    if path.exists():
        _verify(path, expected)
    else:
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            download = Path(tmp) / path.name
            with urllib.request.urlopen(url, timeout=120) as response, download.open("wb") as f:
                shutil.copyfileobj(response, f)
            _verify(download, expected)
            download.replace(path)
    return path


def _check_record(record, key):
    if (record.get("status") != "success" or record.get("reflect_answer")
            or not isinstance(record.get(key), str) or not record[key].strip()):
        raise ValueError("Expected a successful cachly retrieval with context only")


def _check_groups(suite, groups, data):
    if len(groups) != len(data):
        raise ValueError(f"{suite} conversation count mismatch")
    if suite == "locomo":
        for i, row in enumerate(data):
            group = f"locomo_exp_user_{i}"
            records = groups.get(group, [])
            # The same question can occur twice within one conversation.
            expected = Counter(q["question"] for q in row["qa"] if q["category"] != 5)
            if Counter(r["query"] for r in records) != expected:
                raise ValueError(f"Question coverage mismatch in {group}")
            for r in records:
                _check_record(r, "context")
        return

    # LME IDs contain the official run label, shard and dataset row index.
    seen = set()
    for group, records in groups.items():
        i = int(group.rsplit("_", 1)[-1])
        if i in seen or not 0 <= i < len(data) or len(records) != 1:
            raise ValueError(f"Invalid or duplicate LongMemEval group {group}")
        seen.add(i)
        record, row = records[0], data[i]
        _check_record(record, "search_context")
        if (record["question"], record["date"], record["category"], record["golden_answer"]) != (
                row["question"], row["question_date"], row["question_type"], row["answer"]):
            raise ValueError(f"Question metadata mismatch in {group}")


def validate_archive(suite, archive, source):
    """Return the step-2 payload. Never extract files, run release code or import answers."""
    url, expected = RELEASES[suite]
    _verify(archive, expected)
    _verify(source, DATA_SHA256[suite])
    root = url.rsplit("/", 1)[1].removesuffix(".tar.gz")
    name = f"{root}/results/cachly_{suite}_search_results.json"
    with tarfile.open(archive, "r:gz") as bundle:
        member = bundle.getmember(name)
        if not member.isfile():
            raise ValueError(f"Expected a regular file at {name}")
        with bundle.extractfile(member) as f:
            content = f.read()
    with source.open(encoding="utf-8") as f:
        _check_groups(suite, json.loads(content), json.load(f))
    return content
