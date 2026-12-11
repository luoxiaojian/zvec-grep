"""Run native history context against fixed returned seeds in isolated DB copies."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
import os
from operator import itemgetter
from pathlib import Path
import shutil
import subprocess
import time

from history_ablation import ENCODING_FILE, ENCODING_SHA
from history_live_compare import check, digest, jsonl, metric, native_text, repack
from history_probe import ARTIFACTS, gzline, read_scope_writes, sha, visible_events


def score_case(result, search, parts, blocks, matched, encoder):
    native = search["tool_output"]
    hits = result["hits"]
    pieces = [(h["evidence"]["event_id"], native_text(h), h) for h in hits]
    body = "\n".join(text for _,text,_ in pieces)
    check(result["context"] == body and result["returned_bytes"] == len(body.encode()) <= 24576,
          "native context response and independently rendered rows differ")
    decisions = result["decisions"]
    seed_positions = [i for decision in decisions for i in decision["seed_ranks"]]
    check(sorted(seed_positions) == list(range(1,len(native["hits"])+1)), "seed decisions missing or duplicated")
    reported = [ref for decision in decisions for ref in decision["delivered"]]
    check(reported == [h["evidence"] for h in hits], "decision/output reference mismatch")
    check(len({h["evidence"]["event_id"] for h in hits}) <= 20, "context source-event cap")
    permitted = {(h["evidence"]["event_id"], h["evidence"]["revision"]) for h in native["hits"]}
    for h in hits:
        ref = h["evidence"]
        check((ref["event_id"],ref["revision"]) in permitted and ref["scope"] == search["scope"]
              and ref["snapshot"] == native["snapshot"] and ref["branch"] == "main", "hydration outside seeds")
    labels = set(matched["labels"])
    check(labels == set(search["evaluation"]["gold"]), "mismatched score annotations")
    touched, whole = visible_events(hits, parts, blocks)
    any_raw = metric(touched, whole, labels)
    chosen, packed = repack(pieces, matched["token_cap"], encoder)
    touched, whole = visible_events([h for _,h in chosen], parts, blocks)
    scored = dict(legacy=matched["legacy"]["metrics"], search=matched["native"]["metrics"],
                  host_simulation=matched["host_simulation"]["hydrate_if_fits"]["metrics"],
                  context_at_byte_cap=any_raw, context_at_token_cap=metric(touched, whole, labels))
    return scored, packed


def write_report(output, summary):
    rows = []
    for group, data in summary.items():
        arms = data["arms"]
        rows.append("<tr>"+"".join(f"<td>{v}</td>" for v in (
            group, data["eligible"], arms["legacy"]["all_whole"], arms["search"]["all_whole"],
            arms["context_at_byte_cap"]["all_whole"], arms["context_at_token_cap"]["all_whole"],
            data["mean_context_bytes"], data["mean_repacked_tokens"]))+"</tr>")
    report = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>原生 context 回读实测</title><style>*{box-sizing:border-box}body{max-width:54rem;margin:auto;padding:1rem;font:16px/1.7 system-ui,sans-serif;color:#173839}.scroll{overflow:auto}table{border-collapse:collapse;min-width:40rem;width:100%}th,td{padding:.4em;text-align:left;border-bottom:1px solid #ccd}th{background:#edf4f2}a{color:#075f5d}</style>
<h1>原生 context 接口回读实测</h1><p>每题直接使用历史搜索工具实际返回的证据引用，在源 history 工作区的独立副本上以 direct 模式调用 context。请求中只有 scope、分支、快照、原引用及 24,576 字节预算。没有用标准答案选择种子、改变排名或调用答题模型。</p>
<p>表中计数要求交付每个标注事件的全部非空正文及图片说明字节。旧文件适配与原生搜索两列是按原题预算重放实际工具正文。原生 context 的两列分别为真实接口输出，以及在此输出上按旧题 cl100k_base token 上限和 20 个源事件重新打包后的结果。</p>
<div class="scroll"><table><thead><tr><th>题组 / 向量名额</th><th>可评题</th><th>旧文件</th><th>原生搜索</th><th>真实 context 字节预算</th><th>真实 context 再按旧预算</th><th>平均输出字节</th><th>平均重打包 tokens</th></tr></thead><tbody>"""+"".join(rows)+"""</tbody></table></div><p><a href="summary.json">事件命中、整条命中与配对变化</a>　<a href="receipts.jsonl.gz">逐题原生请求、响应和计分</a>　<a href="manifest.json">版本、源库及检查结果</a></p></html>"""
    (output/"results.html").write_text(report)


def verify_input(path):
    m = json.loads((path/"manifest.json").read_bytes())
    hashes = m.get("output_sha256") or m.get("outputs_sha256")
    check(hashes and all(sha(path/name) == expected for name,expected in hashes.items()), "incomplete input " + str(path))
    return m


def run(args):
    os.umask(0o077)
    source_run, matched_run, output = [p.resolve() for p in (args.run,args.matched,args.output)]
    binary = args.zg.resolve(strict=True)
    live = verify_input(source_run)
    matched_manifest = verify_input(matched_run)
    check(matched_manifest["live_manifest_sha256"] == sha(source_run/"manifest.json"), "matched run belongs to a different search")
    cache = ARTIFACTS / "tiktoken"
    check(sha(cache/ENCODING_FILE)==ENCODING_SHA, "unexpected tokenizer")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    output.mkdir(parents=True,exist_ok=False)
    srcdb, copydb = source_run/"workspaces", output/"workspaces"
    # Preserve the frozen workspace, including any legacy database imported on first open.
    source_hashes = {str(p.relative_to(srcdb)):sha(p) for p in srcdb.rglob("*") if p.is_file()}
    shutil.copytree(srcdb, copydb)
    check(all(sha(copydb/name) == h for name,h in source_hashes.items()), "database copy differs")
    all_events = {}
    for scope, batches in groupby(jsonl(source_run/"writes.jsonl.gz"), key=itemgetter("scope")):
        _, parts, blocks = read_scope_writes(batches)
        all_events[scope] = (parts, blocks)
    summary = defaultdict(lambda:dict(queries=0, eligible=0, bytes=0, tokens=0, arms=defaultdict(Counter), changes=Counter()))
    receipt_count = 0
    env = {k:os.environ[k] for k in ("HOME","PATH","LANG","TMPDIR") if k in os.environ}
    env["ZVEC_GREP_HOME"] = str(ARTIFACTS/"zg-home")
    manifest = dict(action="live native history context in direct mode; no answer, judging or embedding",
                    search_manifest=sha(source_run/"manifest.json"), matched_manifest=sha(matched_run/"manifest.json"),
                    source_search_run=str(source_run),source_matched_run=str(matched_run),source_model=live["model"],
                    vector_projection=live.get("vector_projection","body"), binary_sha256=sha(binary),
                    source_databases_sha256=source_hashes, script_sha256=sha(Path(__file__)), scopes=len(all_events),
                    accounting="raw native context under its requested 24576 bytes, plus re-packed actual returned rows with legacy cl100k tokens and <=20 unique events; whole = all source text/caption bytes")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    with gzip.open(output/"receipts.jsonl.gz","xt",encoding="utf-8") as trace:
        for search, matched in zip(jsonl(source_run/"retrieval.jsonl.gz"),jsonl(matched_run/"matched-traces.jsonl.gz"),strict=True):
            scope, native = search["scope"], search["tool_output"]
            check((scope,search["reserve"],search["query"]) == (matched["scope"],matched["reserve"],matched["query"]),
                  "search/matched receipt alignment")
            req = dict(scope=scope,branch="main",snapshot=native["snapshot"],
                       seeds=[h["evidence"] for h in native["hits"]],max_bytes=24576)
            argv = [str(binary),"--history","context","--mode","direct","--root",str(copydb/scope)]
            start = time.monotonic()
            proc = subprocess.run(argv, input=json.dumps(req), text=True, encoding="utf-8", env=env,
                                  capture_output=True,timeout=120,check=False)
            rec = dict(id=matched["id"],scope=scope,reserve=search["reserve"],group=matched["group"],
                       category=matched["category"],query=matched["query"],argv=argv,request=req,
                       exit_code=proc.returncode,elapsed_s=time.monotonic()-start,stderr=proc.stderr)
            if proc.returncode:
                gzline(trace,dict(**rec,stdout=proc.stdout))
                raise RuntimeError(f"context failed for {matched['id']}: {proc.stderr[-1200:]}")
            response = json.loads(proc.stdout)
            rec["response"] = response
            rec["response_stdout_sha256"] = digest(proc.stdout)
            try:
                parts, blocks = all_events[scope]
                scores, packed = score_case(response,search,parts,blocks,matched,enc)
            except Exception:
                gzline(trace,rec)
                raise
            rec.update(evaluation=dict(eligible=matched["eligible"],labels=matched["labels"],scores=scores),
                       legacy_token_cap=matched["token_cap"], repacked=packed)
            gzline(trace,rec)
            receipt_count += 1
            k = f"{matched['group']}-reserve{search['reserve']}"
            s = summary[k]
            s["queries"] += 1
            s["bytes"] += response["returned_bytes"]
            s["tokens"] += packed["tokens"]
            if matched["eligible"]:
                s["eligible"] += 1
                for arm,m in scores.items():
                    s["arms"][arm].update({key:int(m[key]) for key in ("any","all","any_whole","all_whole")})
                before = scores["search"]["all_whole"]
                after = scores["context_at_token_cap"]["all_whole"]
                s["changes"].update(gain=after and not before, loss=before and not after)
    for s in summary.values():
        s["mean_context_bytes"] = round(s["bytes"]/s["queries"],2)
        s["mean_repacked_tokens"] = round(s["tokens"]/s["queries"],2)
    check(all(sha(srcdb/name)==h for name,h in source_hashes.items()), "source workspace changed")
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    write_report(output,summary)
    manifest.update(receipts=receipt_count, original_databases_verified_after=True,
                    output_sha256={name:sha(output/name) for name in ("summary.json","receipts.jsonl.gz","results.html")})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zg", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
