# Exact search on Git revisions

Run these commands at the root of a Git checkout. The commits, trees and blobs
must be available locally. This mode uses the Git executable and the existing
embedded grep matcher. It requires no model, checkout change or daemon.

```sh
base=$(git merge-base main HEAD)
zg --index --rg --rev "$base"
zg --rg --rev HEAD -F -i -m 101 -e 'SearchOptions' -- src
zg --index --rg --rev HEAD
zg --rg --rev HEAD -g '*.rs' 'fn (open|close)'
zg --index --rg --drop
```

The build default is HEAD. A search without `--rev` retains live working-tree
semantics, including uncommitted files and the existing ignore rules. A revision
search resolves the commit once and searches regular tracked files, including
hidden and ignored files. Symlinks and submodules are excluded. Use UTF-8 paths
inside the repository. Positional paths select files or directory prefixes.
Globs, file types, regex syntax and case sensitivity follow managed rg.
Git pathspec magic and PCRE are outside this interface. Filesystem timestamps,
following symlinks, custom ignore files and `--files` are unavailable with
`--rev`. Pattern files are query inputs on the local filesystem.

## Search contract

Both CLI modes run locally and respect the same storage override. The output
contains Git-ordered paths, line numbers relative to each file and source
text, including trailing whitespace. LF terminates output lines. With CRLF
inputs the CR is preserved unless `--crlf` is requested. Context is read from
the same version. Embedded grep handles binary detection and BOM decoding.
Consumers needing Git attributes, textconv or Git-specific regex behavior
should keep a Git fallback.

The optional acceleration layer is transparent to the caller. Use `--debug`
to see which source handled a revision query.

| Diagnostic | Source |
| --- | --- |
| `grep-index` | Exact tree in the catalog, including another commit with the same tree |
| `grep-delta` | Most recently built tree with deleted and replaced paths masked and missing blobs read from Git |
| `grep-git` | Direct scan of the resolved Git blobs when no usable index exists |

Queries never persist deltas. To reuse a new revision, explicitly build it.
An invalid commit or unreadable Git input is an error. The working tree is
never substituted for a requested commit.

## Storage and replacement

The index contains unencrypted source bytes, including binary files. Keep
its home private. The default is `~/.zvec-grep`, overridden by
`ZVEC_GREP_HOME` and then `--home`. Under that home, `rg-index/v1` holds a
directory per canonical repository path. The latest three explicitly built
trees have independent file tables and share immutable packs. Each pack
targets 4 MiB and keeps whole files, so a large blob can exceed that size.
Older packs are collected when no retained table references them. The
limit counts trees, not bytes. Dropping this index leaves workspace models
and the semantic index intact.

The public boundary is `ContextOptions.revision` and `rg_index::{build, drop_index}`.
The lexical layer owns options, final matching, output order, context and
limits. The private packed backend owns candidate enumeration, storage,
integrity checks and reading file bytes. A new backend may skip candidates
only if it can rule out matches under the requested matcher options. Preserve
the direct blob scan as the reference and use a new storage format directory
for incompatible layouts. Keep tests for exact tree, delta and scan paths
across any backend change.

For example, a future trigram index could take required literals from the
compiled pattern, intersect posting lists and pass the remaining files to
the verifier. If a pattern has no safe required literal, search every selected
file. For a delta, remove stale base paths and include eligible new blobs even
when no base posting matches. A replacement verifier must preserve paths,
line contents, offsets, ordering and limits on all three paths. Index format
and backend selection stay out of query arguments and result items.

See the [OCR replay method](../../benchmarks/rg-index/method.md) and
[cross-process tests](../../crates/zg/tests/rg_index.rs).
