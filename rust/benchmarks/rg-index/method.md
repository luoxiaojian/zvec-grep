# Replay OCR literal searches on Git revisions

[queries.json](queries.json) contains 16 ordinary requests and three optional
requests that timed out during the original review. The sample comes from the
native Open Code Review 1.14.6 runs in Round 20 of AACR-Bench v2.1. Each record
identifies the PR, both revisions, the run and the one-based trace line. All
queries target the PR head. The older revision is the merge base.

Use Python 3.9 or later, Git and a release build of `zg` with revision search.
Provide local Git repositories at `<root>/<owner>/<repo>` containing both
commits and their blobs. The checked-out branch can differ from the PR head.
Run from the zvec-grep repository root and choose a new output file.

```sh
python3 rust/benchmarks/rg-index/replay.py \
  --repos /path/to/repositories --zg rust/target/release/zg \
  --output /tmp/rg-index.jsonl
```

With the original study directory, replace `--repos /path/to/repositories`
with `--round20 /path/to/round20` to use the existing repository paths in
`sources/<id>.json`. To verify the fixture against the archived traces, run

```sh
python3 rust/benchmarks/rg-index/extract.py /path/to/round20 \
  | diff -u rust/benchmarks/rg-index/queries.json -
```

For each of the five large PRs the extractor visits low and then medium effort.
It keeps the first two distinct hits, one miss and one truncated result when
available. Selection is limited to single-line, repository-wide literals on the
new side with at most 65,536 characters in the reply. The optional timeout
group contains the three eligible Appwrite requests. The fourth timeout had a
directory filter. This sample cannot estimate latency across all OCR calls.

See the [five-repository measurements](results.md) for timings and build costs.

## Measurement

For a quick check, add `--case 76 --repeats 1`. By default the script runs
three rounds per query. It shuffles the four commands with a fixed seed per
query and rotates the order each round. Add `--include-slow` to measure the
timeout group separately. The subprocess limit is 300 seconds to allow Git
to complete past OCR's ten-second deadline.

| Mode | Operation at the PR head |
| --- | --- |
| `git` | Run the original Git grep command on the resolved commit |
| `no-index` | Search Git blobs with the embedded matcher |
| `base-only` | Reuse the merge-base index and apply tree changes for each query |
| `head-index` | Search the index built for the requested tree |

Each zg mode uses a separate temporary `ZVEC_GREP_HOME`. The script builds
each index once, then measures startup, search and output capture. It leaves
the OS page cache intact. An untimed repeat of the first query checks the
backend in debug logs. The script also checks that file names, sizes and
modification times in each cache remain unchanged during search.
After timing, it adds the head to the base-only cache and checks that both
versions are still indexed. The incremental build record includes the extra
disk space for the complete head mapping as well as any new blob data.

The JSONL includes build time and logical bytes, individual query times in
milliseconds, and the median of per-query medians for each group. The script
compares ordered paths, line numbers and content through the 101-line per-file
limit. It marks trailing whitespace removed by the CLI as `trim-end`. All
differences fail the run. `matches_trace` checks each backend's reconstructed
100-line OCR reply against the stored digest, including the number of matching
files. Historical timeouts have no reply digest. The parser targets these
fixtures and assumes that matched paths contain no colons or newlines.
