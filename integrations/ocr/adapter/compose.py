"""Compose a v3-compatible receipt from independent ZG commands.

No MCP code_search, semantic retrieval, model calls or query rewriting here.
The file and row order is significant to the reviewer. See 1b3d9c7
zg-transport-mcp/src/code_search.rs, format_rg_matches_enriched.
"""
from pathlib import PurePosixPath


def _body(command, args, files, boost, limit, budget):
    def rank(path):
        priority, exact, _ = files[path]
        # Rust Path::cmp compares components (not raw slash-separated strings).
        return priority, path not in boost, not exact, PurePosixPath(path).parts

    total = sum(len(rows) for _, _, rows in files.values())
    cap = limit if len(files) <= 3 else 25 if len(files) <= 10 else 12
    count = used = 0
    selected = {}
    for path in sorted(files, key=rank):
        if count >= limit or used >= budget:
            break
        used += len(path.encode()) + 12
        if used > budget and count:
            break
        for line, content in files[path][2][:cap]:
            cost = len(content.encode()) + 14
            if count >= limit or used >= budget or (used + cost > budget and count):
                break
            selected.setdefault(path, []).append((line, content))
            count += 1
            used += cost

    lookup = [(path, [n for n, _ in rows if n is not None])
              for path, rows in list(selected.items())[:30]]
    lookup = [(path, nums) for path, nums in lookup if nums]
    scopes = command("enclosing", rows=lookup) if lookup else {}
    labels = {(path, n): name for path, n, name in scopes.get("labels", [])}
    sensitivity = "case-sensitive" if args["case_sensitive"] else "case-insensitive"
    out = [f"Search results for '{args['query']}' ({sensitivity}):\n"]
    for path, rows in selected.items():
        out.append(f"\nFile: {path}\n")
        last = None
        for line, content in rows:
            label = labels.get((path, line))
            if label is not None and label != last:
                out.append(f"[in {label}]\n")
                last = label
            out.append(f"{line}|{content}\n" if line is not None else f"{content}\n")
    if count < total:
        out.append(f"\n[Showing {count} of {total}+ matches across {len(files)} files "
                   "(production files prioritized); narrow file_patterns or query for more.]\n")
    return "".join(out)


def compose(command, params):
    """command raises on primary rg failure. Optional stage errors return {}."""
    args = dict(params)
    limit = args.pop("max_matches")
    args["query"] = args["query"].strip()
    patterns = args["file_patterns"]
    result = command("rg", **args, limit=600)
    files = result["files"]
    symbol = result["symbol"]
    defs = (command("find_definition", symbol=symbol, file_patterns=patterns,
                    file_count=len(files), wide=False) if symbol else {})
    edges = (command("incoming", symbol=symbol, file_patterns=patterns)
             if defs.get("callable") else {})
    if files:
        header = defs.get("header", "") + edges.get("header", "")
        if header:
            header += "\n"
        boost = set(defs.get("boost", ())).union(edges.get("boost", ()))
        return header + _body(command, args, files, boost, limit, max(4000, 14000 - len(header.encode())))

    # A real file with zero matches is a negative control. Only relax a
    # missing literal path. Never drop a glob just because no text matched.
    if result["missing"]:
        if symbol:
            wide = command("find_definition", symbol=symbol, file_patterns=[], file_count=0, wide=True)
            if wide.get("header"):
                return wide["header"]
        wide = command("rg", **dict(args, file_patterns=[]), limit=80)
        if wide.get("files"):
            return ("[Specified file_patterns path(s) do not exist; top workspace matches (production prioritized)]\n"
                    + _body(command, args, wide["files"], set(), 25, 5000))

    if not patterns and defs.get("suggestions"):
        return "No exact text matches.\n[Closest indexed symbol definitions]:\n" + "".join(defs["suggestions"])
    mode = ("regex (use_perl_regexp: true)" if args["regex"] else
            "literal. If you intended a regex search, set use_perl_regexp: true")
    return f"No matches found\nSearch mode: {mode}."
