"""Offline score audit. Only the selected case/arm directories are eligible."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import score

ARMS = ("native", "v3", "aligned")


def activity(folder):
    review = score.read(folder / "review.json")
    if "tool_calls" not in review:
        # The offline judge fixture intentionally contains no tool events.
        return {}
    by_tool = review["tool_calls"].get("by_tool") or {}
    errors = review["tool_calls"].get("failure_by_tool") or {}
    usage = [score.read(p).get("usage") or {} for p in (folder / "review").glob("*.usage.json")]
    return dict(code_search=by_tool.get("code_search", 0), search_failures=errors.get("code_search", 0),
                file_read=by_tool.get("file_read", 0), review_requests=len(usage),
                review_tokens=sum(u.get("total_tokens") or 0 for u in usage),
                missing_usage=sum(not u.get("total_tokens") for u in usage))


def pooled(rows, ids):
    if not ids:
        return {"prs": 0, "precision": None, "recall": None, "f1": None}
    totals = {key: sum(rows[k][key] for k in ids)
              for key in ("valid", "comments", "covered", "expected", "calls")}
    if all("review_requests" in rows[k] for k in ids):
        for key in ("code_search", "search_failures", "file_read", "review_requests",
                    "review_tokens", "missing_usage"):
            totals[key] = sum(rows[k][key] for k in ids)
    p = 100 * totals["valid"] / (totals["comments"] or 1)
    r = 100 * totals["covered"] / totals["expected"]
    return dict(prs=len(ids), **totals, precision=p, recall=r, f1=2*p*r/(p+r or 1))


def group(rows, arms):
    ids = set.intersection(*(set(rows[arm]) for arm in arms))
    stats = {arm: pooled(rows[arm], ids) for arm in arms}
    diff = {f"{b}-{a}": stats[b]["f1"] - stats[a]["f1"] if ids else None
            for a, b in combinations(arms, 2)}
    return dict(prs=len(ids), scores=stats, delta_f1=diff)


def report(root, arms, ids=None):
    data = score.cases()
    ids = ids or list(data)
    score.check(arms and set(arms) <= set(ARMS) and len(arms) == len(set(arms)), "Invalid arms")
    score.check(set(ids) <= data.keys() and len(ids) == len(set(ids)), "Unknown or duplicate PR")
    rows = {arm: {} for arm in arms}
    invalid = []
    for case in ids:
        for arm in arms:
            folder = root / case / arm
            if not (folder / "judge.json").is_file():
                continue
            try:
                score.check(not (root / case).is_symlink() and not folder.is_symlink(),
                            "Unexpected symlink")
                result = score.run(folder, data[case], False)
                score.check(result["state"] == "verified", "Incomplete replay")
                rows[arm][case] = dict(result, **activity(folder))
            except Exception as exc:
                invalid.append(dict(case=case, arm=arm, error=type(exc).__name__))
    return dict(selected_prs=len(ids), invalid=invalid,
                completed={a: pooled(rows[a], rows[a]) for a in arms},
                common=group(rows, arms),
                paired={f"{b}-{a}": group(rows, (a, b)) for a, b in combinations(arms, 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--case", action="append", help="Repeat to limit the PR set")
    args = parser.parse_args()
    output = report(args.root.resolve(strict=True), args.arms, args.case)
    print(json.dumps(output, indent=2))
    if output["invalid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
