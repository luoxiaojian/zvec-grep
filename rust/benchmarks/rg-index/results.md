# Revision grep on five OCR reviews

For repeated whole-tree literal searches, build an index once per active
repository. When the merge base is already indexed, use it immediately for
PR head queries. Persist the head if more queries justify the extra build.
An uncached scan lost to Git on 15 of 16 ordinary queries.

## Query time

Each cell is the median in milliseconds across queries after taking the median
of three fresh processes per query. All four commands targeted the same PR
head. The base-only column includes computing the changes on each query.

| Repository | Queries | git grep | Head indexed | No index | Base only |
| --- | ---: | ---: | ---: | ---: | ---: |
| microsoft/typescript-go | 4 | 455.86 | 62.68 | 577.64 | 98.64 |
| appwrite/appwrite | 4 | 346.08 | 58.62 | 427.86 | 86.04 |
| elastic/elasticsearch | 4 | 400.10 | 56.08 | 557.44 | 87.13 |
| ClickHouse/ClickHouse | 3 | 252.04 | 56.88 | 449.36 | 84.61 |
| nodejs/node | 1 | 468.84 | 69.54 | 704.00 | 97.98 |
| **Ordinary** | **16** | **382.30** | **58.54** | **549.43** | **89.23** |
| Appwrite historical timeouts | 3 | 9175.23 | 63.59 | 451.27 | 135.70 |

Both indexed modes beat Git on all 16 ordinary queries. Dividing Git time by
zg time for each query and then taking the median gives **6.82×** with the
head indexed, **0.79×** with no index, and **4.30×** with only the base.
The last row is separate because those calls hit OCR's original ten-second
deadline. The replay allowed Git to finish.

All 171 comparisons against Git matched in order, path, line number and text.
All 192 reconstructed replies with an archived reference matched its digest.
The three historical timeouts have only the live Git comparison.

## Build cost

Build measurements are single observations. Sizes are logical MiB. Adding the
head to the base stores new blob data and a complete file table. The last two
columns estimate how many similar ordinary queries repay a build, rounding up
the build time divided by the median paired saving in each repository.

| Repository | Fresh head (ms) | MiB | Add head (ms) | Extra MiB | Fresh vs Git | Add vs base only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| typescript-go | 1053 | 173.3 | 180 | 11.72 | 3 | 5 |
| appwrite | 713 | 154.0 | 189 | 5.86 | 3 | 7 |
| elasticsearch | 1386 | 293.8 | 207 | 5.62 | 5 | 7 |
| ClickHouse | 1010 | 258.0 | 194 | 3.74 | 6 | 8 |
| node | 1964 | 468.3 | 278 | 4.87 | 5 | 10 |

## Scope and reproduction

Measured 2026-12-15 on an Apple M6 with 16 GiB RAM, Apple Git 2.54.0 and a
release build based on upstream `b750627`. Follow the [replay method](method.md)
with `--include-slow --repeats 3` and the [pinned sample](queries.json).
An interrupted Elasticsearch run exhausted temporary storage. Its entire
case was discarded and rerun with the same executable and fixtures.

The host page cache was left intact. There is no resident index process.
Each invocation allocates buffers, verifies the selected packs and scans
their contents. Cold disk reads, peak memory, larger diffs, path-restricted
queries, PCRE and end-to-end review time remain unmeasured here. The sample
is too small to estimate a production latency distribution. See the
[revision search contract](../../docs/development/rg-revisions.md) before
selecting requests for an OCR adapter.
