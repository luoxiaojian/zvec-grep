"""Compare frozen Potion file retrieval and a completed native history_probe run.

Repack exactly the forwarded rows at the legacy question's cl100k_base context
budget. Emit one trace per question/reserve, without rerunning retrieval.
"""
import argparse
import collections
import gzip
import hashlib
from html import escape
import json
from itertools import groupby
from operator import itemgetter
import os
from pathlib import Path
import sys

from bench import ARTIFACTS, DATA, OMNI
from cachly_replay import DATA_SHA256
from history_ablation import ENCODING_FILE, ENCODING_SHA, offline
from history_probe import events, questions, sha, source_map, text_parts, visible_events


def check(ok, why):
    if not ok:
        raise ValueError(why)


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as src:
        for line in src:
            yield json.loads(line)


def load_gz(path):
    with gzip.open(path) as src:
        return json.load(src)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def native_text(hit):
    speaker = hit.get("actor") or hit["role"]
    body = hit["text"]
    if not body.startswith(speaker + ":"):
        body = speaker + ": " + body
    stamp = hit["recorded_time"]
    return f"[{stamp['literal']}] {body}" if stamp is not None else body


def repack(items, cap, enc):
    kept, lines, trace = [], [], []
    seen = set()
    for rank, (event, rendered, hit) in enumerate(items, 1):
        tokens = len(enc.encode_ordinary("\n".join(lines + [rendered])))
        if len(seen | {event}) > 20:
            decision = "source_message_cap"
        elif tokens > cap:
            decision = "token_cap"
        else:
            kept.append((event, hit))
            seen.add(event)
            lines.append(rendered)
            decision = "keep"
        trace.append(dict(returned_rank=rank, event=event, ref=hit["evidence"] if hit else None,
                          proposed_tokens=tokens, decision=decision, text=rendered))
    context = "\n".join(lines)
    return kept, dict(selected_events=[e for e,_ in kept], context=context, context_sha256=digest(context),
                      tokens=len(enc.encode_ordinary(context)), decisions=trace)


def grouped_pack(hits, written, cap, enc, *, expand):
    """Simulate a host read by event in first-hit order, keeping the native renderer."""
    events_in_rank_order = collections.defaultdict(list)
    for rank, hit in enumerate(hits, 1):
        events_in_rank_order[hit["evidence"]["event_id"]].append((rank, hit))
    kept, lines, decisions = [], [], []
    accepted_events = 0
    for event_id, ranked_hits in events_in_rank_order.items():
        found = [hit for _,hit in ranked_hits]
        event = written[event_id]
        source_hits = []
        for part in event["parts"]:
            if part["kind"] not in ("text", "caption") or not part.get("text"):
                continue
            ref = dict(found[0]["evidence"], part_id=part["part_id"], byte_start=0, byte_end=len(part["text"].encode()))
            source_hits.append(dict(evidence=ref, role=event["role"], actor=event.get("actor"),
                                    recorded_time=event.get("recorded_time"), text=part["text"]))
        complete_refs = {(h["evidence"]["part_id"], h["evidence"]["byte_start"], h["evidence"]["byte_end"]) for h in source_hits}
        returned_refs = {(h["evidence"]["part_id"], h["evidence"]["byte_start"], h["evidence"]["byte_end"]) for h in found}
        full_lines = [native_text(h) for h in source_hits]
        trial = len(enc.encode_ordinary("\n".join(lines+full_lines)))
        decision = dict(event=event_id, input_ranks=[rank for rank,_ in ranked_hits], complete_event_tokens_if_taken=trial,
                        needed_source_expansion=not complete_refs <= returned_refs, accepted=[], rejected=[])
        if accepted_events == 20:
            decision["action"] = "source_message_cap"
        elif expand and trial <= cap:
            decision["action"] = "hydrate_from_receipt" if decision["needed_source_expansion"] else "deliver_complete_event"
            kept.extend(source_hits)
            lines.extend(full_lines)
            decision["accepted"] = [h["evidence"] for h in source_hits]
        else:
            decision["action"] = "over_budget_fallback" if expand else "group_original_spans"
            for h in found:
                text = native_text(h)
                tokens = len(enc.encode_ordinary("\n".join(lines+[text])))
                if tokens > cap:
                    decision["rejected"].append({"ref": h["evidence"], "proposed_tokens": tokens})
                    continue
                kept.append(h)
                lines.append(text)
                decision["accepted"].append(h["evidence"])
        accepted_events += bool(decision["accepted"])
        decisions.append(decision)
    context = "\n".join(lines)
    count = len(enc.encode_ordinary(context))
    check(count <= cap and accepted_events <= 20, "grouped delivery budget")
    return kept, dict(context=context, context_sha256=digest(context), tokens=count,
                      source_events=accepted_events, decisions=decisions)


def metric(touched, whole, labels):
    return dict(any=bool(touched & labels), all=bool(labels) and labels <= touched,
                any_whole=bool(whole & labels), all_whole=bool(labels) and labels <= whole,
                touched=sorted(touched & labels), whole=sorted(whole & labels))


def score_questions(archive, run, live_manifest, output, enc):
    by_suite = {suite:json.loads((OMNI / path).read_bytes()) for suite,path in DATA.items()}
    baseline = {}
    for suite in DATA:
        path = archive / "logs/mini-gpt-r1/analysis" / f"{suite}-paired.jsonl"
        for row in jsonl(path):
            baseline[row["id"]] = row
    stash, by_scope = {}, {}
    expected, scores, sums = set(), [], collections.defaultdict(collections.Counter)
    scope_map = {}
    for suite, rows in by_suite.items():
        all_rows = live_manifest["all"]
        prefix = live_manifest["lme_prefix"]
        indices = range(len(rows)) if suite == "locomo" or all_rows else sorted(set(range(prefix)) | {76})
        for idx in indices:
            scope = f"{suite}-{idx}"
            q = questions(suite, rows[idx], live_manifest["locomo_per_conversation"], all_rows)
            for key, text, labels, category, mapped in q:
                qid = f"lme:{idx}" if suite == "lme" else f"locomo:{idx}:{key}"
                group = "bike" if suite == "lme" and idx == 76 and not all_rows and prefix <= 76 else suite
                scope_map[scope,key] = (qid, text, set(labels), str(category), bool(labels) and mapped, group)
                expected.update((qid,v) for v in live_manifest["reserves"])
    writes = iter(groupby(jsonl(run / "writes.jsonl.gz"), key=itemgetter("scope")))
    host_scores = collections.defaultdict(list)
    trace_path = output / "matched-traces.jsonl.gz"
    with gzip.open(trace_path, "xt", encoding="utf-8") as traces:
        for live in jsonl(run / "retrieval.jsonl.gz"):
            scope, reserve = live["scope"], live["reserve"]
            suite, idx = scope.split("-")
            idx = int(idx)
            qid, query, labels, category, eligible, group = scope_map[scope,live["question_id"]]
            check((qid,reserve) in expected, f"unexpected query/reserve {qid} {reserve}")
            expected.remove((qid,reserve))
            check(query == live["query"] and set(live["evaluation"]["gold"]) == labels and
                  eligible == live["evaluation"]["eligible"], f"question/gold mismatch {qid}")
            if scope not in by_scope:
                # Store only this active scope. Both inputs are clustered by scope.
                by_scope.clear()
                src = by_suite[suite][idx]
                source_events = list(events(suite, src, scope))
                write_scope, batches = next(writes)
                check(write_scope == scope, "unexpected native write stream scope")
                stored = {}
                for batch in batches:
                    for envelope, ack in zip(batch["events"], batch["receipts"], strict=True):
                        event_id = envelope["event_id"]
                        check(envelope["scope"]==ack["scope"]==scope and ack["event_id"]==event_id and
                              ack["revision"]==1 and event_id not in stored, "invalid ingest evidence")
                        stored[event_id] = envelope
                check(text_parts(source_events) == text_parts(stored.values()), "writes differ from raw source")
                ids = {e["legacy_file"]:e["event_id"] for session in source_map(suite, src)
                       for e in session["records"] if "legacy_file" in e}
                corpus_path = archive / "qwen-v4-gpt-r2/retrieval" / suite / "corpora" / f"{idx}.json.gz"
                docs = load_gz(corpus_path)
                check(set(ids) == set(docs), f"stable/legacy source map {scope}")
                by_scope[scope] = (text_parts(source_events), docs, ids, stored)
            parts, docs, ids, stored = by_scope[scope]
            base = baseline[qid]
            check(base["query"] == query and {ids[n] for n in base["evidence_files"]} == labels and
                  eligible == (bool(base["evidence_files"]) and not base["evidence_unmapped"]),
                  f"legacy labels differ {qid}")
            if qid not in stash:
                file = archive / "omni/results" / suite / "zg-mini-gpt-r1/local/trace" / base["zg"]["trace_artifact"]
                receipt = load_gz(file)
                check(receipt["ok"] and receipt["query"] == query and receipt["native_hits"] == base["zg"]["native_hits"]
                      and receipt["selected"] == list(dict.fromkeys(receipt["native_hits"])), f"legacy native hits {qid}")
                old_items = [(ids[n], docs[n], None) for n in receipt["selected"]]
                original = "\n".join(text for _,text,_ in old_items)
                cap = len(enc.encode_ordinary(original))
                check(original == receipt["context"] and digest(original) == base["zg"]["context_sha256"], f"legacy bytes {qid}")
                chosen, old = repack(old_items, cap, enc)
                old_hits = {e for e,_ in chosen}
                check(old["context"] == original and len(chosen) == len(old_items), f"legacy pack {qid}")
                old["metrics"] = metric(old_hits, old_hits, labels)
                old["native_fragment_hits"] = receipt["native_hits"]
                old["receipt"] = str(file.relative_to(archive))
                old["receipt_sha256"] = sha(file)
                stash[qid] = (old, cap)
            old, cap = stash[qid]
            result = live["tool_output"]
            items = [(h["evidence"]["event_id"], native_text(h), h) for h in result["hits"]]
            actual = "\n".join(text for _,text,_ in items)
            check(actual == result["context"] and len(actual.encode()) == result["returned_bytes"], f"native renderer {qid}")
            for h in result["hits"]:
                check(h["evidence"]["scope"] == scope and h["evidence"]["snapshot"] == result["snapshot"], f"scope {qid}")
            chosen, new = repack(items, cap, enc)
            touched, whole = visible_events([h for _,h in chosen], parts)
            new["metrics"] = metric(touched, whole, labels)
            new["native_bytes"] = result["returned_bytes"]
            new["native_tokens"] = len(enc.encode_ordinary(actual))
            new["native_considered"] = len(result["candidates"])
            new["native_returned"] = len(result["hits"])
            new["native_context_sha256"] = digest(actual)
            host = {}
            for key, expand in (("group_returned", False), ("hydrate_if_fits", True)):
                delivered, host_arm = grouped_pack(result["hits"], stored, cap, enc, expand=expand)
                t, w = visible_events(delivered, parts)
                host_arm["metrics"] = metric(t, w, labels)
                host[key] = host_arm
                host_scores[group,reserve,key].append((eligible,new["metrics"],host_arm["metrics"],
                                                       host_arm["tokens"],[d["action"] for d in host_arm["decisions"]]))
            r = dict(id=qid,reserve=reserve,query=query,group=group,category=category,scope=scope,
                     eligible=eligible,labels=sorted(labels), token_cap=cap, legacy=old, native=new, host_simulation=host)
            traces.write(json.dumps(r, ensure_ascii=False, separators=(",",":"))+"\n")
            scores.append((group,reserve,old["metrics"],new["metrics"],eligible))
            sums[group,reserve].update(questions=1, legacy_tokens=old["tokens"], native_tokens=new["tokens"])
    check(next(writes, None) is None, "extra scopes in write receipts")
    check(not expected, f"{len(expected)} missing native query/reserve receipts")
    out = {}
    for (group,reserve), counts in sums.items():
        data = [(a,b) for g,r,a,b,eligible in scores if g==group and r==reserve and eligible]
        summary = {}
        for key in ["any","all","any_whole","all_whole"]:
            summary[key] = dict(legacy=sum(a[key] for a,b in data), native=sum(b[key] for a,b in data),
                                gain=sum(not a[key] and b[key] for a,b in data),
                                loss=sum(a[key] and not b[key] for a,b in data))
        out[f"{group}-reserve{reserve}"] = dict(queries=counts["questions"],eligible=len(data),
            mean_legacy_tokens=round(counts["legacy_tokens"]/counts["questions"],2),
            mean_native_tokens=round(counts["native_tokens"]/counts["questions"],2), **summary)
    for (group,reserve,key), observations in host_scores.items():
        pair = [(x,y) for eligible,x,y,_,_ in observations if eligible]
        data = {metric:dict(native=sum(x[metric] for x,y in pair), host=sum(y[metric] for x,y in pair),
                            gain=sum(not x[metric] and y[metric] for x,y in pair),
                            loss=sum(x[metric] and not y[metric] for x,y in pair))
                for metric in ("any","all","any_whole","all_whole")}
        data["actions"] = dict(collections.Counter(a for _,_,_,_,actions in observations for a in actions))
        data["mean_tokens"] = round(sum(n for _,_,_,n,_ in observations)/len(observations), 2)
        out[f"{group}-reserve{reserve}"].setdefault("host_simulation", {})[key] = data
    return out


def report_html(summary, projection):
    rows = []
    for label, result in summary.items():
        group, reserve = label.rsplit("-reserve", 1)
        title = {"lme": "LongMemEval", "bike": "自行车（单题）", "locomo": "LoCoMo"}[group]
        whole = result["all_whole"]
        host = result["host_simulation"]
        row = [title, reserve, result["eligible"], whole["legacy"], whole["native"],
               host["group_returned"]["all_whole"]["host"], host["hydrate_if_fits"]["all_whole"]["host"],
               f'{result["mean_legacy_tokens"]:.1f} / {result["mean_native_tokens"]:.1f} / {host["hydrate_if_fits"]["mean_tokens"]:.1f}']
        rows.append("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>原生 history 与文件适配，同题同预算</title><style>
*{{box-sizing:border-box}}body{{max-width:58rem;margin:auto;padding:1rem;font:16px/1.7 system-ui,sans-serif;color:#1a3538}}
h1,h2{{line-height:1.35}}.scroll{{max-width:100%;overflow:auto}}table{{width:100%;min-width:44rem;border-collapse:collapse}}
td,th{{text-align:left;vertical-align:top;padding:.5rem;border-bottom:1px solid #ccd9d4}}th{{background:#eaf3f0}}a{{color:#056657}}
</style><h1>旧文件适配与原生 history 的证据交付</h1>
<p>模型为本地 Potion，原生 history 向量输入配置为 <code>{escape(projection)}</code>。两边使用同一道题，并逐题沿用旧文件适配实际交付的 cl100k_base 正文 tokens 上限，最多 20 个源事件。每个版本先做自己的检索，再对它真实返回的文本按预算重放。</p>
<h2>多少题的全部标注事件都完整送到模型接口？</h2>
<p>每道题要求所有标注事件的非空正文和图片说明字节都进入工具返回。这个口径比只命中事件 ID 严格。一次局部命中有时已足够答对，因此这里测量证据完整性，最终答题效果需独立验证。</p>
<div class="scroll"><table><thead><tr><th>题组</th><th>向量名额</th><th>可评题</th><th>旧文件适配</th><th>原生实际返回再限额</th><th>宿主仅归组</th><th>宿主回读整条</th><th>平均 tokens（旧 / 原生 / 回读）</th></tr></thead><tbody>
{''.join(rows)}</tbody></table></div>
<h2>宿主回读意味着什么？</h2>
<p>两个宿主对照都按首次命中的顺序合并同一事件。仅归组保留原命中片段。回读策略从真实写入回执恢复该事件的完整正文和图片说明，能装下就交付全部，装不下则逐一尝试已返回的原片段。两者使用相同渲染器和预算。这是对宿主读取行为的离线模拟，没有重新查询、重新答题或调用模型。</p>
<p>原生结果先受到自己的 24,576 字节、20 候选及 20 返回部件限制。重打包只能使用已经返回的命中，无法看到之前被截断的条目。旧文件和原生事件的索引、渲染以及排序粒度也有区别。</p>
<p><a href="summary.json">汇总、进退及补回次数</a>　<a href="matched-traces.jsonl.gz">逐题源文本、预算与决策</a>　<a href="manifest.json">版本、口径与校验和</a></p></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path, help="completed history_probe directory")
    p.add_argument("--output", required=True, type=Path, help="new output directory")
    args = p.parse_args()
    sys.addaudithook(offline)
    os.umask(0o077)
    run, output, archive = args.run.resolve(), args.output.resolve(), ARTIFACTS.resolve()
    live = json.loads((run / "manifest.json").read_bytes())
    check(live["model"]=="local/potion-retrieval-32m" and live["inputs"]==DATA_SHA256 and
          live["candidate_limit"]==live["limit"]==20, "incompatible live protocol")
    check(live.get("output_sha256") and all(sha(run/name)==digest for name,digest in live["output_sha256"].items()),
          "live run incomplete or outputs changed")
    check(all(sha(OMNI/path)==DATA_SHA256[suite] for suite,path in DATA.items()), "changed dataset")
    cache = archive / "tiktoken"
    check(sha(cache/ENCODING_FILE)==ENCODING_SHA,"changed tokenizer")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    import tiktoken
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    summary = score_questions(archive, run, live, output, tiktoken.get_encoding("cl100k_base"))
    (output/"summary.json").write_text(json.dumps(summary, indent=2))
    (output/"results.html").write_text(report_html(summary, live.get("vector_projection", "body")))
    manifest = dict(mode="offline retrieval-only; common budget on actual returned rows, not new model inference",
                    source_live=str(run), live_manifest_sha256=sha(run/"manifest.json"), live=live,
                    legacy="zg-mini-gpt-r1, original unchanged question, file-based Potion native hybrid top20",
                    score="any/all touch an annotated event; any_whole/all_whole require all nonempty body/caption bytes of the event. Native image bytes/URLs are outside this metric.",
                    budget="legacy original cl100k_base context tokens per query and <=20 unique source messages; only entire actually delivered rows may be packed. Preserve each arm's order and renderer; skip rows that exceed budget. No backfill from rejected earlier stages.",
                    host_simulation="After grouping actually returned hits by first event occurrence, group_returned retains only returned spans; hydrate_if_fits uses append-only full source body/caption in stored part order if it fits, otherwise only returned spans. Simulated from actual write receipts, no get RPC, novel model inference or gold-guided picks. Uses identical budgets and renderer.",
                    scope="The native call's 24,576-byte and 20-part guard already applies; this analysis cannot undo its prior truncation. Source granularity, formatting and upstream ranking differ between implementations.",
                    code_sha256=sha(Path(__file__)), probe_helpers_sha256=sha(Path(__file__).with_name("history_probe.py")),
                    tokenizer=tiktoken.__version__, inputs=DATA_SHA256, args=sys.argv,
                    output_sha256={f:sha(output/f) for f in ("matched-traces.jsonl.gz","summary.json","results.html")})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
