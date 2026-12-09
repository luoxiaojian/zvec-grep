"""Retrieval-only replay of archived native routes and block membership.

From benchmarks/session-memory:
    .venv/bin/python history_ablation.py --out artifacts/history-ablation-v2

Requires the private qwen-v4-gpt-r2 and context-history-study archives from the
2026-12-09 experiment plus the local cl100k tokenizer. Uses no model endpoint.
Outputs are created exclusively; use a new directory for each replay.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from html import escape
from collections import deque
from itertools import groupby
import json
import os
from pathlib import Path
import re
import sys

SUITES = {"lme": 500, "locomo": 1540}
K = 20
VECTOR_RESERVE = 10
PAIR_TOKENS = 256
ENCODING_FILE = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
ENCODING_SHA = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
QWEN = Path("qwen-v4-gpt-r2/retrieval")
PAIR = Path("context-history-study/native-probe/paired-turns")
TURN = re.compile(r"^(s\d{6})-m(\d{6})\.txt$")
HEADER = re.compile(r"^\[[^\]\n]+\] ([^:\n]+):")
BASE = "qwen_native"
FUSION = "qwen_vector_reserve"
GROUP = "qwen_neighbor_whole"
MEMBER = "qwen_neighbor_members"
POTION = "potion_pair_whole"
POTION_MEMBER = "potion_pair_members"
FALLBACK = "qwen_neighbor_split_if_capped"
POTION_FALLBACK = "potion_pair_split_if_capped"
COMPARISONS = ((BASE, FUSION), (GROUP, MEMBER), (GROUP, FALLBACK),
               (POTION, POTION_MEMBER), (POTION, POTION_FALLBACK))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def offline(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("frozen replay requires local input only")


def init_worker(root):
    global artifacts, encoding
    artifacts = Path(root)
    sys.addaudithook(offline)
    cache = artifacts / "tiktoken"
    check(sha((cache / ENCODING_FILE).read_bytes()) == ENCODING_SHA, "cl100k cache checksum")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    import tiktoken
    encoding = tiktoken.get_encoding("cl100k_base")


def cost(text):
    return len(encoding.encode_ordinary(text))


def read_frozen(path, manifest):
    raw = (artifacts / path).read_bytes()
    manifest[str(path)] = sha(raw)
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


class Corpus:
    def __init__(self, docs):
        self.docs = docs
        self.lengths = {}

    def lengths_for(self, name):
        if name not in self.lengths:
            text = self.docs[name]
            # Each next message starts with an ISO date and the same cl100k
            # regex boundary. Each completed pack is also retokenized in full.
            check(text.startswith("[") and text[1].isdigit(), "missing rendered date")
            self.lengths[name] = (cost(text), cost(text + "\n[0") - cost("[0"))
        return self.lengths[name]

    def neighborhood(self):
        """Disjoint adjacent unlike-speaker turns, both short, within a session."""
        pairs = {}
        names = sorted(self.docs)
        i = 0
        while i < len(names):
            first = names[i]
            group = (first,)
            if i + 1 < len(names):
                nxt = names[i + 1]
                sess, seq = TURN.fullmatch(first).groups()
                nsess, nseq = TURN.fullmatch(nxt).groups()
                left, right = self.docs[first], self.docs[nxt]
                a, b = HEADER.match(left), HEADER.match(right)
                if (nsess == sess and int(nseq) == int(seq) + 1 and a and b and a[1] != b[1]
                        and cost(left.split("] ", 1)[1] + "\n" + right.split("] ", 1)[1]) <= PAIR_TOKENS):
                    group = (first, nxt)
            for name in group:
                pairs[name] = group
            i += len(group)
        return pairs


def pack(groups, corpus, cap, *, ranks=None, split_if_capped=False):
    """Pack groups atomically, or visit one ranked member per group before partners."""
    steps = []
    if ranks is None or split_if_capped:
        steps = [(i, list(group)) for i, group in enumerate(groups, 1)]
    else:
        later = []
        for i, group in enumerate(groups, 1):
            ordered = sorted(group, key=lambda n: ranks.get(n, sys.maxsize))
            steps.append((i, ordered[:1]))
            later.extend((i, [name]) for name in ordered[1:])
        steps.extend(later)
    selected, used, decisions = [], set(), []
    prefix_tokens = tokens = 0
    queue = deque(steps)
    while queue:
        i, members = queue.popleft()
        if used.intersection(members):
            decisions.append([i, members, "overlap"])
            continue
        lens = [corpus.lengths_for(n) for n in members]
        trial = prefix_tokens + sum(v[1] for v in lens[:-1]) + lens[-1][0]
        reasons = []
        if len(selected) + len(members) > K:
            reasons.append("message_cap")
        if trial > cap:
            reasons.append("token_cap")
        decisions.append([i, members, "+".join(reasons) or "keep", trial])
        if reasons and split_if_capped and len(members) > 1:
            ordered = sorted(members, key=lambda n: ranks.get(n, sys.maxsize))
            queue.extendleft((i, [n]) for n in reversed(ordered))
        if not reasons:
            selected.extend(members)
            used.update(members)
            prefix_tokens += sum(v[1] for v in lens)
            tokens = trial
    body = "\n".join(corpus.docs[n] for n in selected)
    check(cost(body) == tokens <= cap and len(selected) <= K, "pack byte/token accounting")
    return dict(selected=selected, tokens=tokens, context_sha256=sha(body.encode()), decisions=decisions)


def stages(native, corpus):
    rows = [line.removeprefix("[ZG_STAGE] ") for line in native["stderr"].splitlines() if line.startswith("[ZG_STAGE] ")]
    check(len(rows) == 1 and native["returncode"] == 0, "invalid native trace")
    stage = json.loads(rows[0])
    check(set(stage["files"]) == set(corpus.docs) and stage["index_observed"], "native/corpus mismatch")
    fragments = []
    for name, frags in stage["files"].items():
        for frag, item in frags.items():
            rec = item["recall"]
            if rec or item["static_rank"] is not None:
                fragments.append((frag, name, rec.get("fts"), rec.get("vector"),
                                  item["rrf_rank"], item["static_rank"], item["final_rank"]))
    return fragments


def ranked(frags, column):
    return sorted((r for r in frags if r[column] is not None), key=lambda r: r[column])


def alternatives(frags, receipt, pairs, corpus, cap):
    native, final, vector = (ranked(frags, idx) for idx in (5, 6, 3))
    check([r[1] for r in final] == receipt["native_hits"], "frozen native output order")
    check([r[0] for r in native[:K]] == [r[0] for r in final], "frozen native cutoff")
    nslots = len(final)
    protected = vector[:min(VECTOR_RESERVE, nslots)]
    protected_ids = {r[0] for r in protected}
    fused = (protected + [r for r in native if r[0] not in protected_ids])[:nslots]
    native_groups = [(r[1],) for r in final]
    fusion_groups = [(r[1],) for r in fused]
    # The native top K fragment anchors, without extra retrieval. A neighbor
    # coinciding with another anchor is represented by one group only.
    groups = list(dict.fromkeys(pairs[r[1]] for r in final))
    ranks = {r[1]: r[5] for r in reversed(native)}
    arms = {BASE: pack(native_groups, corpus, cap), FUSION: pack(fusion_groups, corpus, cap),
            GROUP: pack(groups, corpus, cap), MEMBER: pack(groups, corpus, cap, ranks=ranks),
            FALLBACK: pack(groups, corpus, cap, ranks=ranks, split_if_capped=True)}
    check(arms[BASE]["selected"] == receipt["selected"] and arms[BASE]["tokens"] == cap
          and arms[BASE]["context_sha256"] == receipt["context_sha256"], "failed to reproduce original context")
    return arms, dict(native=[r[0] for r in final], reserved=[r[0] for r in protected],
                      fused=[r[0] for r in fused], neighbor_groups=groups)


def potion_arms(qid, query, suite, idx, source_mapping, corpus, inputs):
    prefix = PAIR / suite / str(idx) / (qid + ".json.gz")
    full = PAIR / "full-locomo/queries" / (qid + ".json.gz")
    path = full if suite == "locomo" and (artifacts / full).is_file() else prefix
    receipt = read_frozen(path, inputs)
    check((receipt["id"], receipt["query"]) == (qid, query), "Potion query mismatch")
    original = receipt["C_pair"]
    groups = [[m["id"] for m in source_mapping[b]] for b in receipt["top20_blocks"]]
    before = pack(groups, corpus, receipt["budget"])
    check(before["selected"] == original["selected"] and before["context_sha256"] == original["delivered_sha256"],
          "Potion baseline reproduction")
    # Available for every paired trace, including the earlier fixed-prefix run.
    # Prefer a member seen high in the original parallel single-turn search.
    ranks = {n: i for i, n in enumerate(receipt["A_single"]["selected"], 1)}
    after = pack(groups, corpus, receipt["budget"], ranks=ranks)
    fallback = pack(groups, corpus, receipt["budget"], ranks=ranks, split_if_capped=True)
    detail = dict(receipt=str(path), groups=groups, single_order=list(ranks), budget=receipt["budget"])
    return {POTION: before, POTION_MEMBER: after, POTION_FALLBACK: fallback}, detail


def scope(jobs):
    inputs = {}
    first = jobs[0]
    suite, idx = first["suite"], first["conv_idx"]
    docs = read_frozen(QWEN / suite / "corpora" / f"{idx}.json.gz", inputs)
    corpus = Corpus(docs)
    pairs = corpus.neighborhood()
    corpus_sha = sha(compact(docs).encode())
    source_mapping = None
    if suite == "locomo" or idx < 12 or idx == 76:
        source_mapping = read_frozen(PAIR / suite / str(idx) / "membership.json.gz", inputs)
    rows = []
    for job in jobs:
        qid = job["id"]
        receipt = read_frozen(QWEN / suite / "queries" / f"{qid}.json.gz", inputs)
        check(receipt["status"] == "success" and receipt["top_k"] == K
              and receipt["corpus_sha256"] == job["corpus_sha256"] == corpus_sha
              and receipt["id"] == qid and receipt["query"] == job["query"], "receipt mismatches " + qid)
        native_path = QWEN / receipt["trace"]
        native = read_frozen(native_path, inputs)
        check(inputs[str(native_path)] == receipt["native_trace_sha256"], "native trace checksum")
        frags = stages(native, corpus)
        cap = cost(receipt["context"])
        arms, candidates = alternatives(frags, receipt, pairs, corpus, cap)
        row = dict(id=qid, query=job["query"], scope=idx, category=str(job["category"]),
                   qwen_budget=cap, native_trace=str(native_path), fragments=frags, candidates=candidates, arms=arms)
        if source_mapping is not None:
            more, detail = potion_arms(qid, job["query"], suite, idx, source_mapping, corpus, inputs)
            arms.update(more)
            row["potion"] = detail
        rows.append(row)
    return rows, inputs


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def score_arm(arm, labels):
    hits = sorted(labels.intersection(arm["selected"]))
    return dict(hits=hits, any=bool(hits), all=bool(labels) and len(hits) == len(labels))


def aggregate(rows, a, b):
    complete = [r for r in rows if r["eligible"]]
    result = dict(total=len(rows), eligible=len(complete), annotations=sum(len(r["evidence"]) for r in complete))
    for key in ("any", "all"):
        both = [(r["arms"][a][key], r["arms"][b][key]) for r in complete]
        result[key] = dict(before=sum(x for x, y in both), after=sum(y for x, y in both),
                           gain=sum(not x and y for x, y in both), loss=sum(x and not y for x, y in both))
    result["tokens_mean"] = [round(sum(r["arms"][arm]["tokens"] for r in rows) / len(rows), 2) for arm in (a,b)]
    result["messages_mean"] = [round(sum(r["arms"][arm]["messages"] for r in rows) / len(rows), 2) for arm in (a,b)]
    return result


def evaluate(suite, output, inputs):
    labels_path = QWEN / suite / "labels.jsonl"
    labels = {r["id"]: r for r in jsonl(artifacts / labels_path)}
    inputs[str(labels_path)] = sha((artifacts / labels_path).read_bytes())
    rows, examples = [], {}
    with gzip.open(output / f"{suite}-scores.jsonl.gz", "xt", encoding="utf8") as stream:
        for record in jsonl(output / f"{suite}-trace.jsonl.gz"):
            qid = record["id"]
            label = labels.pop(qid)
            evidence = set(label["evidence_files"])
            eligible = bool(evidence) and not label["evidence_unmapped"]
            row = dict(id=qid, category=record["category"], scope=record["scope"], evidence=sorted(evidence),
                       unmapped=label["evidence_unmapped"], eligible=eligible, arms={})
            for name, arm in record["arms"].items():
                row["arms"][name] = dict(**score_arm(arm, evidence), tokens=arm["tokens"], messages=len(arm["selected"]))
            if qid in ("lme:76", "locomo:0:126"):
                examples[qid] = {"scores":row, "replay":record}
            stream.write(compact(row) + "\n")
            rows.append(row)
    check(len(rows) == SUITES[suite] and not labels, "incomplete score coverage")
    summary = {}
    for a,b in COMPARISONS:
        cohort = [r for r in rows if b in r["arms"] and not (a == POTION and r["id"] == "lme:76")]
        slices = sorted({r["category"] for r in cohort})
        summary[b] = dict(baseline=a, overall=aggregate(cohort,a,b),
                          by_category={s:aggregate([r for r in cohort if r["category"] == s],a,b) for s in slices})
        if suite == "locomo":
            summary[b]["by_conversation"] = {str(i):aggregate([r for r in cohort if r["scope"] == i],a,b) for i in range(10)}
    return summary, examples
def html_report(output, summaries, examples):
    names = {FUSION:"Qwen 向量名额", MEMBER:"Qwen 相邻消息，成员优先", POTION_MEMBER:"Potion 原生配对，成员优先",
             FALLBACK:"Qwen 相邻消息，超限才拆", POTION_FALLBACK:"Potion 原生配对，超限才拆"}
    tables = []
    for suite, experiments in summaries.items():
        rows, details = [], []
        for title, data in experiments.items():
            def cells(label, r):
                complete = r["all"]
                return ("<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in
                       (label, f'{r["eligible"]} / {r["total"]}', f'{r["any"]["before"]} → {r["any"]["after"]}',
                        f'{complete["before"]} → {complete["after"]}', f'+{complete["gain"]} / −{complete["loss"]}',
                        " → ".join(str(v) for v in r["tokens_mean"]))) + "</tr>")
            rows.append(cells(names[title], data["overall"]))
            cases = "".join(cells(key, sub) for key, sub in data["by_category"].items())
            details.append(f"<details><summary>{names[title]} · 分题型</summary><div class='table'><table>{table_head()}{cases}</table></div></details>")
        tables.append("<h3>" + ("LongMemEval-S" if suite == "lme" else "LoCoMo") +
                      "</h3><div class='table'><table>" + table_head() + "".join(rows) + "</table></div>" + "".join(details))
    bike = examples["lme:76"]
    helmet = "s000010-m000006.txt"
    frag = min((r for r in bike["replay"]["fragments"] if r[1] == helmet and r[3]), key=lambda r:r[3])
    pos = {}
    for arm in (BASE, FUSION):
        sel = bike["replay"]["arms"][arm]["selected"]
        pos[arm] = f"工具正文第 {sel.index(helmet) + 1} 条" if helmet in sel else "未交付"
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定检索回执重放 · 会话历史</title><style>
*{{box-sizing:border-box}}body{{max-width:60rem;margin:auto;padding:1.5rem clamp(.9rem,3vw,2.5rem);font:16px/1.75 system-ui,sans-serif;color:#193637;background:#fffefa}}
h1,h2,h3{{line-height:1.3}}h2{{border-top:1px solid #c9dbd4;padding-top:.9em}}a,summary{{color:#155e57}}summary{{cursor:pointer}}details{{padding:.4em 0}}
.table{{overflow:auto}}table{{min-width:41rem;width:100%;border-collapse:collapse;font-size:.93em}}td,th{{text-align:left;padding:.45em;border-bottom:1px solid #cdd}}th{{background:#edf4f0}}code{{overflow-wrap:anywhere}}
</style><h1>会话历史的融合截断与成员打包</h1>
<p>这是已有检索回执的逐题离线重放。每题沿用对应模型原始返回正文的 cl100k_base token 数，最多 20 条消息。全齐、任一分别表示交付所有标注消息、至少一条标注消息。LongMemEval 按标记消息，LoCoMo 按标注映射到的消息。缺少标注或映射不全的题不计命中率，仍纳入平均 tokens。下表显示实际命中题数，所有组都单独核对去重与逐字节正文哈希。</p>
<h2>在原预算内，哪种策略保住了证据？</h2>{''.join(tables)}
<h2>自行车开支题</h2><p>含 $120 头盔的原话在冻结 Qwen 向量通道为第 {frag[3]}，词法第 {frag[2]}，RRF 第 {frag[4]}。原混合策略{pos[BASE]}，保留前十向量名额后为{pos[FUSION]}。本次只检查回执里有没有这条证据，未重新答题或判分。该题此前已经用于分析，不宜当作独立留出题。</p>
<h2>怎样区分融合、成员优先和超限拆分</h2><ul>
<li>Qwen 向量名额先保留向量前 10 个片段，再用冻结 static 排名填满剩余候选，总候选不超过原生 final 的 20 个，按该顺序读取完整消息、去重、遇预算不足跳过。基线与原始回执逐题核对完全相同。变化同时影响最终集合及其顺序，两者合起来构成被测策略。</li>
<li>Qwen 相邻消息以冻结原生前 20 个单条片段为锚点，在同一 session 的已渲染消息序列中按源顺序组成不重叠邻组。两条连续、不同说话人、正文合计至多 256 tokens 才能合并。命中的组扩展成员并去重，两边使用完全相同的组和预算。整组法按原序同时取两条。成员优先法先从每组拿冻结单条 static 排名更高的一条，再尝试其余成员。这里没有重算 Qwen 双轮 embedding。</li>
<li>Potion 使用早先真实双轮索引的前 20 块，保留原语料和 Potion 原有 token 上限。成员优先时，优先选择在同期单消息检索最终返回中名次较高的一条，缺排名或并列沿用组内顺序。逐题按原始回执核对整块打包哈希。LoCoMo 含全部 1,540 题；LongMemEval 仅有事先固定的前 12 题，另有自行车单题记在明细中。</li>
<li>“超限才拆”来自对成员优先负结果的跟进，同一批数据被重复用来诊断。若整组可放，原样接收；若受消息数或 token 上限阻挡，按同一个成员排名尝试分别交付。这一规则保留了大多数原有组，先前 v1 回执保存在独立目录。</li>
</ul><p>证据标签在检索回执写完之后才用于打分。平均 tokens 指本地 tokenizer 计算的工具正文；宿主组装提示后可能改变顺序、删减内容。该实验没有调用模型，也没有测量生产引擎新接入的实时索引、最终 QA、网络延迟或账单。所有阈值都对两套数据保持一致，结果只作为同配置回归依据。</p>
<h2>复核数据</h2><p><a href="summary.json">完整汇总与分会话统计</a>　<a href="examples.json">两题候选、证据及打包决策</a>　<a href="manifest.json">输入输出校验、版本、命令及字段说明</a></p>
<p><a href="lme-trace.jsonl.gz">LongMemEval 检索明细</a>　<a href="lme-scores.jsonl.gz">逐题计分</a>　<a href="locomo-trace.jsonl.gz">LoCoMo 检索明细</a>　<a href="locomo-scores.jsonl.gz">逐题计分</a></p></html>"""
    with (output / "results.html").open("x", encoding="utf-8") as stream:
        stream.write(body)


def table_head():
    return "<thead><tr>" + "".join(f"<th>{x}</th>" for x in ("策略或题型", "可评 / 总题", "任一命中", "全部证据齐全", "新增 / 失去全齐", "平均 tokens")) + "</tr></thead>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    check(args.workers > 0, "positive worker count required")
    os.umask(0o077)
    root, output = args.artifacts.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    global artifacts
    artifacts = root
    summaries, inputs, examples = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(root,)) as executor:
        for suite, count in SUITES.items():
            plan = QWEN / suite / "plan.jsonl"
            inputs[str(plan)] = sha((root / plan).read_bytes())
            frozen_manifest = read_frozen(QWEN / suite / "manifest.json", inputs)
            jobs = list(jsonl(root / plan))
            check(len(jobs) == len({j["id"] for j in jobs}) == count and all(j["suite"] == suite for j in jobs), "incomplete plan")
            work = [list(qs) for _,qs in groupby(jobs, key=lambda j:j["conv_idx"])]
            trace = output / f"{suite}-trace.jsonl.gz"
            with gzip.open(trace, "xt", encoding="utf-8", compresslevel=3) as stream:
                for records, hashes in executor.map(scope, work):
                    for r in records:
                        stream.write(compact(r) + "\n")
                    inputs.update(hashes)
            summaries[suite], cases = evaluate(suite, output, inputs)
            examples.update(cases)
            print(suite, {k:v["overall"] for k,v in summaries[suite].items()}, frozen_manifest, flush=True)
    write_json(output / "summary.json", summaries)
    write_json(output / "examples.json", examples)
    html_report(output, summaries, examples)
    out_hashes = {p.name:sha(p.read_bytes()) for p in sorted(output.iterdir())}
    import tiktoken
    write_json(output / "manifest.json", dict(
        evaluation="frozen retrieval-only, one deterministic replay per question; no model/API calls",
        command=sys.argv, python=sys.version, tiktoken=tiktoken.__version__, tokenizer="cl100k_base",
        tokenizer_sha256=ENCODING_SHA, script_sha256=sha(Path(__file__).read_bytes()), k=K,
        vector_reserve=VECTOR_RESERVE, pair_max_tokens=PAIR_TOKENS, archived_roots=[str(QWEN),str(PAIR)],
        policy="UTF-8 newline joined rendered source messages, cl100k_base per question original returned tokens; 20 raw candidate slots and up to 20 deduped source messages; no gold at selection.",
        cohort="Potion paired LongMemEval contains fixed first 12; lme:76 shown only as a separate diagnostic. All Qwen arms cover 500 LME + 1540 LoCoMo.",
        trace_columns=dict(fragments=["fragment_id","message_id","fts_rank","vector_rank","rrf_rank","static_rank","final_rank"],
                           decisions=["group_rank","member_ids","decision","resulting_tokens_if_taken (absent on overlap)"]),
        inputs_sha256=dict(sorted(inputs.items())), outputs_sha256=out_hashes))


if __name__ == "__main__":
    main()
