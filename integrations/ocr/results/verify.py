"""Recompute historical OCR comparisons from public per-PR counts, offline."""

import csv
import hashlib
import io
import random
from collections import Counter, defaultdict
from pathlib import Path

CSV = Path(__file__).with_name("per-pr.csv")
CSV_SHA256 = "04d0421dcae4c424087169ca81c347facd49a6242b5e3efb393ae4c1680137d9"
ARMS = ("r18_native", "r18_v3", "r18_combo", "r20_plain", "r20_combo", "r22_v3", "r22_aligned")
CORE = ("r18_native", "r18_v3", "r22_v3", "r22_aligned")
EXCLUDED = ("vllm-project/vllm", "19756")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def load():
    raw = CSV.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == CSV_SHA256, "Unexpected historical data digest")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    check(len(rows) == len({(r["repo"], r["pr"]) for r in rows}) == 148, "Duplicate or missing PR")
    check(sum(int(r["r22_groups"]) for r in rows) == 366, "Unexpected group count")
    for row in rows:
        for arm in ARMS:
            omitted = (row["repo"], row["pr"]) == EXCLUDED and arm not in CORE[1:]
            values = [v for k, v in row.items() if k.startswith(arm + "_") and k != "r18_native_vs_frozen"]
            if omitted:
                check(all(v == "" for v in values), "Unpaired historical result")
                continue
            check(all(v.isdecimal() for v in values), "Incomplete score")
            valid, comments, covered, expected = counts(row, arm)
            check(valid <= comments and valid <= covered <= expected, "Invalid coverage")
        common = [int(row[a + "_covered"]) - int(row[a + "_only"]) for a in CORE[2:]]
        check(common[0] == common[1] >= 0, "Inconsistent R22 overlap")
    return rows


def counts(row, arm):
    return [int(row[k]) for k in (arm + "_valid", arm + "_comments", arm + "_covered", "expected")]


def rates(valid, comments, covered, expected):
    precision = 100 * valid / (comments or 1)
    recall = 100 * covered / (expected or 1)
    return precision, recall, 2 * precision * recall / (precision + recall or 1)


def pooled(rows, arm):
    return list(map(sum, zip(*(counts(r, arm) for r in rows))))


def interval(rows, left, right):
    """Use identical repository draws on both arms, and pool before computing F1."""
    by_repo = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    blocks = [pooled(group, left) + pooled(group, right) for group in by_repo.values()]
    rng = random.Random(20261227)
    diffs = []
    for _ in range(10_000):
        sample = rng.choices(blocks, k=len(blocks))
        totals = list(map(sum, zip(*sample)))
        diffs.append(rates(*totals[:4])[2] - rates(*totals[4:])[2])
    diffs.sort()
    return diffs[249], diffs[9749]


def report(label, rows, arms, contrasts):
    print(f"\n{label}  PRs={len(rows)}  repos={len({r['repo'] for r in rows})}")
    print("arm             valid/posts   hits/refs    P(%)   R(%)     F1   searches    reads    tokens")
    f1 = {}
    for arm in arms:
        v, n, h, r = pooled(rows, arm)
        p, recall, f1[arm] = rates(v, n, h, r)
        calls = sum(int(x[arm + "_code_search"]) for x in rows)
        reads = sum(int(x[arm + "_file_read"]) for x in rows)
        tokens = sum(int(x[arm + "_tokens"]) for x in rows) if arm + "_tokens" in rows[0] else "-"
        print(f"{arm:14}  {v:4}/{n:<5}    {h:3}/{r:<4}    {p:5.2f}  {recall:5.2f}  {f1[arm]:5.2f}"
              f"   {calls:8}  {reads:7}  {tokens:>9}")
    for left, right in contrasts:
        # Keep the historical direction before taking the two order statistics.
        if left == "r20_combo" or (left, right) == ("r22_aligned", "r22_v3"):
            upper, lower = interval(rows, right, left)
            low, high = -lower, -upper
        else:
            low, high = interval(rows, left, right)
        print(f"{left} - {right}  {f1[left] - f1[right]:+.3f}  95% [{low:+.2f}, {high:+.2f}]")


def main():
    rows = load()
    paired = [r for r in rows if r["r18_native_valid"] != ""]
    partition = [r for r in paired if r["r18_native_vs_frozen"] != "different"]
    exact = [r for r in paired if r["r18_native_vs_frozen"] == "exact"]
    check((len(paired), len(partition), len(exact)) == (147, 92, 76), "Unexpected cohort")
    report("R22 / fixed groups", rows, CORE[2:], [("r22_aligned", "r22_v3")])
    outcomes = Counter()
    for row in rows:
        v3, aligned = (rates(*counts(row, arm))[2] for arm in CORE[2:])
        outcomes["win" if aligned > v3 else "loss" if aligned < v3 else "tie"] += 1
    print("R22 aligned vs v3", dict(outcomes))
    for arm in CORE[2:]:
        failed = sum(int(r[arm + "_code_search_failed"]) for r in rows)
        only = sum(int(r[arm + "_only"]) for r in rows)
        print(f"{arm}  code_search failures={failed}  exclusive hits={only}")
    report("R18, R20 and R22 / common PRs", paired, ARMS, [
        ("r18_v3", "r18_native"), ("r18_combo", "r18_native"),
        ("r20_combo", "r20_plain"), ("r22_aligned", "r22_v3"),
        ("r22_aligned", "r18_native"), ("r22_v3", "r18_v3"),
    ])
    report("Cross-run / same file partition", partition, CORE, [("r22_aligned", "r18_native")])
    report("Cross-run / same labels and order", exact, CORE, [("r22_aligned", "r18_native")])


if __name__ == "__main__":
    main()
