# Session memory QA

Compare three ways of selecting historical messages for the same question.
This local E2E suite uses [OmniMemEval at f231d8c](https://github.com/MemTensor/OmniMemEval/tree/f231d8c815a165b8be730cc11976e3c9b08710f2).
Its answer prompts, judge, metrics and original cachly client stay unchanged.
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
python -m pip install python-dotenv requests pandas rich
python bench.py prepare
python -m unittest -v test_session
```

Setup fetches pinned code under ignored `artifacts/omni/` and applies
[`omni.patch`](omni.patch). Re-run prepare after editing the client.
Tests use synthetic messages, real upstream ingestion and dispatch functions,
a mock zg process and a mock cachly transport. A shell routing test substitutes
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
python artifacts/omni/data/longmemeval/prepare_longmemeval.py --variant s
python artifacts/omni/data/locomo/prepare_locomo.py
```

Download only the datasets you intend to use. The patch pins both dataset
URLs. Use a fresh checkout for initial downloads because the upstream scripts
can reuse existing files. All commands below use the same version label for
paired runs. Choose a new label for a new trial, including after a failure.

```sh
python bench.py retrieve lme recent --version v1
python bench.py retrieve lme zg --version v1
```

Substitute `locomo` for `lme` to run the other suite. The first zg index
can download the local embedding model. No LLM account is needed for these
two backends. Only the optional cachly arm needs a dedicated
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
answers. Install the upstream scoring dependencies and set the `ANSWER_*`
and `EVAL_*` model, base URL and key fields in the ignored `.env`. Both
clients use OpenAI-compatible endpoints. Use the same settings across arms.
The example uses the model IDs from the published protocol. Change them
consistently if unavailable. Auxiliary NLP metrics can download model files.

```sh
python -m pip install -r artifacts/omni/requirements_user_memory.txt
python bench.py answer lme recent --version v1
python bench.py answer lme zg --version v1
python bench.py compare lme --version v1
# Optional, after cachly retrieval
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
- `cachly` uses upstream's own add/search/delete client and returns up to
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
- Report the upstream fraction judged correct over all scored questions and
  mean context tokens. K is fixed, token budgets can differ. Inspect raw
  ranks, actual token usage, failures and retry logs before attributing a
  change to retrieval. Compare published scores only as external references.
- Archive `artifacts/omni/results/<suite>/<backend>-<version>/` with the
  command manifests, SHA-256 hashes, dependency versions (`pip freeze`),
  stage logs, raw responses, grades and model settings. The local clients
  retain `local/retrieval.jsonl` even after streaming cleanup. It records
  native hits, selected files, build and total seconds. First search includes
  lazy indexing. Every zg query includes CLI startup. Keep the artifacts
  private and outside Git.
