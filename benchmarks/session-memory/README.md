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
[`omni.patch`](omni.patch) and [`qwen.patch`](qwen.patch). Re-run prepare after editing the client.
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

- `recent` returns the last 20 messages in dataset order, oldest first,
  independent of the question. `zg` writes the same dated, speaker-labelled
  messages as individual text files and indexes only that conversation.
  The unchanged question goes to native hybrid search in direct mode with
  `local/potion-retrieval-32m`. For the top 20 native hits, fetch each full
  message once in first-hit order. Multiple hits on one message can yield
  fewer than 20 messages. No backfill, summaries or extra reranker.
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
  native hits, selected files, build and total seconds. First search includes
  lazy indexing. Every zg query includes CLI startup. Keep the artifacts
  private and outside Git.
