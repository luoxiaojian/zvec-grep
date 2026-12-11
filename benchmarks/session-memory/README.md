# Session memory QA

Compare three ways of selecting historical messages for the same question.
This local E2E suite uses [OmniMemEval at f231d8c](https://github.com/MemTensor/OmniMemEval/tree/f231d8c815a165b8be730cc11976e3c9b08710f2).
It keeps the upstream prompts, grading rules and live cachly client.
Retrieval can run separately without answer or judge keys.

| Suite | Fixed input | Scored questions |
| --- | --- | ---: |
| `lme` | [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f), MIT | 500 |
| `locomo` | [LoCoMo10](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376), categories 1–4 | 1,540 |

LoCoMo by Maharana et al. is [CC BY-NC 4.0](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt).
Observe its attribution and noncommercial terms. No dataset or service credentials ship here.

## Offline mock tests

Use Python 3.11 or 3.12, Git and Bash on macOS or Linux. From the repository root:

```sh
cd benchmarks/session-memory
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python bench.py prepare
python -m unittest -v test_session test_replay test_qwen
```

Setup fetches pinned code under ignored `artifacts/omni/` and applies
[`omni.patch`](omni.patch), [`qwen.patch`](qwen.patch) and
[`locomo-session.patch`](locomo-session.patch). Re-run prepare after editing the client.
Tests use synthetic messages, real upstream ingestion and dispatch functions,
a mock zg process, synthetic release archives and mock HTTP transports for
cachly and the Qwen SDK requests. A shell routing test substitutes
a recorder for Python. No dataset, index, model or API key is needed.
For local adapter tests without the upstream checkout, use
`python -m unittest -v test_session.LocalTest` with python-dotenv installed.

## Prepare a real run

Continue from this directory. Build the native CLI from the revision under
test, or pass an absolute native binary path with `--zg` during retrieval.
Keep its runtime libraries alongside it. The legacy Node CLI is incompatible.

```sh
(cd ../../rust && cargo build --locked --release -p zg)
cp -n .env.example .env
python -m unittest -v smoke_native
python artifacts/omni/data/longmemeval/prepare_longmemeval.py --variant s
python artifacts/omni/data/locomo/prepare_locomo.py
python bench.py prepare --replay
```

The native smoke test indexes temporary synthetic messages and can download
the local embedding model. The optional `prepare --replay` caches and verifies
both releases against both datasets without creating a run. For a single suite,
download only its dataset and go straight to `replay`. Keep the same version
across arms. Choose a new label for a new trial, including after a failure.

```sh
python bench.py retrieve lme recent --version v1
python bench.py retrieve lme zg --version v1
python bench.py replay lme --version v1
```

Substitute `locomo` for `lme` to run the other suite. These steps need no API key.
[`cachly_replay.py`](cachly_replay.py) verifies dataset and release SHA-256 hashes,
matches every question and imports only search results from
[LongMemEval-S r2](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-lme-results-20261114-r2)
and [LoCoMo](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030).
The original answer and judge outputs are excluded. Treat any recorded search
latency as historical. This comparison measures QA on frozen retrieval.

For live cachly retrieval, replace the `replay` command with the command below.
It requires a dedicated
[cachly AML service](https://github.com/MemTensor/OmniMemEval/blob/f231d8c815a165b8be730cc11976e3c9b08710f2/docs/user_memory/cachly.md).
Set `CACHLY_AML_URL` and `CACHLY_AML_KEY` in `.env`. LongMemEval streaming
deletes the benchmark user's store before and after each case. Use an isolated
service and unique run labels. Record the deployment revision, embeddings
and optional private reranker configuration alongside the run.

```sh
python bench.py retrieve lme cachly --version v1
```

## Answer, judge and compare

The following answer commands **consume API quota** and send questions and
selected history to the configured endpoint. Judging also sends reference
answers. For Alibaba Cloud Model Studio (Beijing), set `DASHSCOPE_WORKSPACE_ID`
and `DASHSCOPE_API_KEY` in the ignored `.env`. The template uses `qwen3.8-flash`
for answers and `qwen3.7-plus-2026-05-26` for grading. To use Max, set
`ANSWER_MODEL=qwen3.7-max` and `EVAL_MODEL=qwen3.8-max` or choose either
for both. The bridge sets `enable_thinking=false` for Qwen 3.7 and 3.8
and keeps temperature zero. Use the same models and endpoints across arms.
Other compatible providers can set the six `ANSWER_*` and `EVAL_*` fields
directly. First use can download NLTK and tiktoken data for lexical scoring.

```sh
python bench.py answer lme recent --version v1
python bench.py answer lme zg --version v1
python bench.py answer lme cachly --version v1
python bench.py compare lme --version v1 --cachly
```

## Protocol and evidence

- `recent` returns the last 20 messages in dataset order, oldest first.
- On LoCoMo, `zg` submits one ordered session per add. The native history
  writer renders speaker-labelled turns with their supplied image captions
  and packs them into blocks of up to 1,500 UTF-8 bytes within that session.
  The unchanged question goes to native hybrid search with local Potion.
  Search takes up to 100 candidates per route and ranks up to 20 hits.
  The context reader returns those full blocks at the same snapshot. The
  LoCoMo run limits the number of results to 20 and passes the returned text
  to the answer stage without an additional memory byte or token budget.
  LongMemEval uses its existing message-file index. For
  its top 20 hybrid hits, zg fetches each full message once in first-hit order.
- Live `cachly` uses upstream's own add/search/delete client and returns up to
  20 records. All three use one store per LoCoMo conversation, including
  supplied image captions, and one isolated history per LongMemEval question.
  Only messages enter the local corpus. Questions, evidence labels, reference
  answers and reports remain outside it. These datasets measure historical
  QA, not per-call window reconstruction.
- `retrieve` runs steps 1–2. `answer` runs steps 3–6 from saved retrieval,
  generating new answers and one judge decision per question. `compare`
  only reads existing grades. It checks full coverage, harness, adapter,
  patch, data hash, K and model IDs. Check provider versions and endpoint
  settings separately. No outliers are dropped. Empty successful searches
  stay in the evaluation. A failed or incomplete run is ineligible.
- Compare all three arms with `--cachly` or omit it for recent and zg only.
  `cachly-replay` identifies historical retrieval in the comparison. Report
  the fraction judged correct over all scored questions. Raw context tokens
  use cl100k_base and can include duplicate LoCoMo speaker sections. Mean
  answer prompt tokens include instructions and the question after deduplication.
  Inspect `token_usage_answer.json` and `token_usage_eval.json` for provider
  usage and any fallback prompt estimates. K is fixed, token budgets can differ. Inspect raw
  ranks, actual token usage, failures and retry logs before attributing a
  change to retrieval. Compare published scores only as external references.
- Archive `artifacts/omni/results/<suite>/<backend>-<version>/` with the
  command manifests, SHA-256 hashes, dependency versions (`pip freeze`),
  stage logs, raw responses, grades and model settings. The local clients
  retain `local/retrieval.jsonl` even after streaming cleanup. It records
  returned hits and elapsed time. LoCoMo zg records the ranked candidates
  and exact delivered context, plus the session writes and block membership
  in `local/ingestion.jsonl`. The message-file backend records selected files
  and lazy index build time. Every zg query includes CLI startup. Keep the
  artifacts private and outside Git.

The [LoCoMo top-20 retrieval comparison](artifacts/locomo-benchmark-top20-v1/index.html)
compares the live zg adapter with the archived live Cachly responses. For a
fresh zg run, use `python bench.py retrieve locomo zg --version <new-version>`.
The report covers all 1,540 queries and measures complete evidence on the
1,527 with fully mapped annotations. It also reports actual memory lengths.

The separate fixed-budget experiment in
[`session-granularity-v1`](artifacts/session-granularity-v1/index.html) ran the
same questions through native message and session-block indexes with local
Potion, MinMax fusion, a 20-hit limit, a 24,576-byte limit and identical
per-question token caps derived from an earlier zg run.
It counts a question as complete when the final reader text contains every
byte of each annotated message body and its supplied caption. Of 1,540
questions, 1,527 have fully mapped evidence. The report links both traces and
the frozen holdout. See its [run instructions](artifacts/session-granularity-v1/ops/reproduce.md)
and [input hashes](artifacts/session-granularity-v1/analysis/manifest.json).

## Frozen history diagnostics

From this directory, replay the archived Qwen hybrid routes and Potion paired
blocks without calling a model:

```sh
.venv/bin/python history_ablation.py --out artifacts/history-ablation-v2
```

Choose an unused output path. Inputs are the 2026-12-09 private
`artifacts/qwen-v4-gpt-r2/retrieval/`, `artifacts/context-history-study/native-probe/paired-turns/`
and cached `artifacts/tiktoken/`. The replay checks archived native ranks and
reproduces the original returned text before testing a ten-slot vector reserve
and two ways of packing group members. Each comparison holds the per-question
token cap fixed. The report counts any/all annotated source messages among
returned messages for questions with fully mapped evidence. Qwen covers both
suites. Potion's paired LongMemEval subset covers the fixed first 12 questions.
The additional bicycle case is shown separately. Open `results.html` in the new
run directory for the results, per-question traces and input/output checksums.

## Live native history diagnostics

Build a Rust binary with the history interface and prepare the pinned datasets
and local Potion model. From this directory run:

```sh
.venv/bin/python history_probe.py --zg ../../rust/target/debug/zg --output artifacts/my-native-history
.venv/bin/python history_live_compare.py --run artifacts/my-native-history --output artifacts/my-native-matched
```

The first command writes LoCoMo session blocks and LongMemEval message events
into fresh workspaces (`--granularity message` selects individual messages for both) and
queries native hybrid search with vector reserves of 0 and 10. It uses the
first 12 LongMemEval questions, bicycle case 76 separately, and the first five
eligible-category questions from each LoCoMo conversation. Use `--all` for both
full suites or `--vector-projection attributed` to test timestamp and speaker
in the vector input. The JSON manifests identify the binary, data and budgets.
The gzipped receipts preserve writes, search responses and scoring. Source IDs
that encode evidence and upstream image-search hints stay in the evaluator's
separate source map.

The second command also needs the matching `mini-gpt-r1` baseline analysis and
native receipts, the frozen Qwen corpus files and cached cl100k tokenizer under
`artifacts/`. It repacks each arm's actual returned rows at the original Potion
question's token budget, up to 20 source events (messages or blocks). The summary reports
both event hits and delivery of every text/caption byte of the annotated events.
The matched report also simulates grouping returned spans and reading an entire
hit event from the recorded source when it fits. Open `results.html` for the
measured and simulated arms. Both commands require unused output paths and
run without answer or judge calls.

To measure the actual native context tool on those returned references, run:

```sh
.venv/bin/python history_context_probe.py --zg ../../rust/target/debug/zg \
  --run artifacts/my-native-history --matched artifacts/my-native-matched \
  --output artifacts/my-native-context
```

This probe uses verified copies of the source databases. Its `results.html`
compares the context response at 24,576 bytes with the same response repacked
at the original per-question token cap. The full JSONL trace retains each
request, response, source span, packing decision and measurement. Context
assembly reads local records without invoking an embedding, answer or judge API.

## Answer and judge a native history run

Use the native probe with `--all` to produce the full receipt set first. Import
one reserve and one delivery mode into a new `zg-history` result arm. From this
directory, for example:

```sh
.venv/bin/python bench.py import-history locomo --run artifacts/my-full-history \
  --reserve 10 --delivery search --version history-v1
```

For actual `context` output, use `--delivery context --context-run
artifacts/my-full-context` with the same search run. Substitute `lme` to import
LongMemEval. The importer checks source hashes, question order and occurrence,
returned text and evidence spans. It rejects sample runs and existing result
paths. The step-2 payload uses Omni's standard conversational wrappers. No model
call is made during import. A subsequent answer command **uses API quota**:

```sh
.venv/bin/python bench.py answer locomo zg-history --version history-v1
```

The answer runner accepts the new result label in a private copy of the pinned
scripts and executes the usual steps 3–6. When baseline arms use the same
version and model settings, use `bench.py compare locomo --version history-v1
--history` to include the native arm. Run `.venv/bin/python -m unittest
test_history_import` for the offline format and integrity checks.

## Filtered LoCoMo latency replay

This retrieval-only benchmark measures one frozen direct-mode hybrid request from
conversation 0 of the pinned LoCoMo10 snapshot. It filters 419 revisions by
session, role and speaker. Nine events match and return ten parts, including a
caption. The bundle contains the complete scope, cached Potion vectors,
request, frozen response and both storage formats. See the dataset attribution
above and the source, binary and model hashes in `fixture/manifest.json`.

Unpack `artifacts/filter-perf-release-v1/zg-filter-q07-macos-arm64.tar.gz`
and run the following inside the extracted directory on Apple Silicon macOS
with Python 3.9 or later. The included executables and model run offline.

```sh
python3 run.py --mode cli --historical --output historical-run
python3 run.py --mode all --repeats 12 --native-repeats 60 --output paired-run
```

The historical schedule primes the caches with three unfiltered pairs and then
measures three filtered pairs. The longer replay primes with two filtered pairs
and alternates execution order. Every measured CLI request starts a new process.
All samples count, including outliers. The runner saves each response and checks
hits, candidate order, context and cache counts. A failed check stops the run.
The separate release-mode scalar benchmark times the same nine event/revision
keys through SQLite and the zvec SDK with the handle held or reopened. Sample
files include the raw times, medians and nearest-rank P95s.

The [runner](filter-perf/run.py), [fixture extractor](filter-perf/extract_fixture.py)
and [native source](filter-perf/native/src/main.rs) also run from this checkout.
Pass `--bundle artifacts/filter-perf-bundle-v1` to the runner from this suite
directory. The local report and stage traces are in that bundle's `report.html`
and `results/`. Runs create new output directories and use scratch copies.
