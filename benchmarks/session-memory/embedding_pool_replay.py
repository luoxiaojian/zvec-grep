"""Compare vector encoders under the same frozen candidate nomination rules."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import gzip
import json

import numpy as np

ART = Path(__file__).resolve().parent / 'artifacts'
ROOT = ART / 'embedding-pool-three-v1'
L = ART / 'locomo-session-pool-audit-v1'
B = ART / 'bge-candidate-both-v1'
BUDGETS = [(75, 25), (80, 20)]

def gz(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)

def records(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)

def load_rank(path, qid, query):
    doc = gz(path)
    assert doc['qid'] == qid and doc['query'] == query, path
    ranks, scores = doc['vector_order'], doc['scores']
    assert len(set(ranks)) == len(ranks) == len(scores) and all(np.isfinite(scores)), path
    assert all(a >= b for a, b in zip(scores, scores[1:])), path
    return ranks

def locomo():
    scopes = {}
    for q in records(L / 'stages/questions.jsonl.gz'):
        scope = int(q['scope']); qid = q['qid']
        if scope not in scopes:
            with np.load(L / f'vector/scores/conv-{scope}.npz') as cache:
                ids = cache['zg_block_ids']
                scopes[scope] = {n:dict(zip(cache['query_ids'], ids[np.argsort(-cache[k], axis=1, kind='stable')].tolist()))
                                 for n,k in [('Potion','zg.potion'), ('BGE-M3','zg.bge')]}
        vr = {k: d[qid] for k,d in scopes[scope].items()}
        assert vr['Potion'] == q['orders']['zg']['vector']
        req = {g:[bid] for g,bid in q['blocks']['zg'].items() if bid}
        yield qid, q['query'], q['eligible'], q['holdout'], req, q['orders']['zg']['fts'], vr, {}, set()

def lme(holdout_only):
    for q in records(B/'comparison/lme-questions.jsonl.gz'):
        if holdout_only and not q['holdout']: continue
        qid = q['qid']; query=q['query']; i=int(qid.split(':')[1])
        req = {g: sorted({r['block'] for r in val}) for g,val in q['required'].items()}
        vr = {'Potion':load_rank(ROOT/f'potion/ranks/{i}.json.gz',qid,query),
              'BGE-M3':load_rank(B/f'lme-vector/ranks/{i}.json.gz',qid,query)}
        fts = gz(B/f'lme-lexical/ranks/{i}.json.gz'); assert fts['qid']==qid and fts['query']==query
        sessions = {b['id']:b['session'] for b in gz(B/f'lme-vector/corpus/{i}.json.gz')['blocks']}
        yield qid, query, bool(q['gold']), q['holdout'], req, fts['fts_order'], vr, sessions,set(q['answer_sessions'])

def run(scope, target):
    target.mkdir(parents=True, exist_ok=False)
    counters=defaultdict(Counter); pairs=defaultdict(Counter); deltas=defaultdict(list)
    with gzip.open(target/'questions.jsonl.gz','wt',compresslevel=4) as trace:
        for suite,rows in [('locomo',locomo()),('lme',lme(scope=='holdout'))]:
            for qid,query,eligible,held,req,fo,ranks,sessions,target_sessions in rows:
                if scope != 'local':
                    ranks['Qwen3.7']=load_rank(ROOT/f'qwen37/ranks/{suite}/{qid}.json.gz',qid,query)
                corpus=set(ranks['BGE-M3'])
                assert all(set(v)==corpus for v in ranks.values())
                assert set(fo)<=corpus and all(set(bs)<=corpus for bs in req.values())
                rec=dict(qid=qid,query=query,eligible=eligible,holdout=held,required=req,
                         target_sessions=sorted(target_sessions),visible_blocks=len(corpus),arms={},fts_top25=fo[:25])
                fpos={b:i for i,b in enumerate(fo,1)}
                slices=['all']+(['holdout'] if held else [])
                rec['gold_block_ranks']={b:{'fts':fpos.get(b)} for bs in req.values() for b in bs}
                for name,vo in ranks.items():
                    pos={b:i for i,b in enumerate(vo,1)}
                    for b,v in rec['gold_block_ranks'].items(): v[name]=pos[b]
                for a,b in BUDGETS:
                    label=f'{a}+{b}'
                    rec['arms'][label]={}
                    for name,vo in ranks.items():
                        v=set(vo[:a]); f=set(fo[:b]); pool=v|f
                        def whole(s):return sorted(g for g,bs in req.items() if bs and set(bs)<=s)
                        hit=whole(pool); vh=whole(v);fh=whole(f)
                        sh={sessions[k] for k in pool} & target_sessions if sessions else set()
                        rec['arms'][label][name]=dict(vector=vo[:a],fts=fo[:b],distinct=len(pool),whole=hit,sessions=sorted(sh))
                        for sl in slices:
                            ct=counters[suite,sl,label,name]
                            ct.update(queries=1,session_eligible=int(bool(target_sessions)),session_all=int(bool(target_sessions) and sh==target_sessions),session_hits=len(sh),session_total=len(target_sessions))
                            if not eligible:continue
                            ct.update(evaluable=1,gold=len(req),complete=int(len(hit)==len(req)),whole_messages=len(hit),
                                      vector_complete=int(len(vh)==len(req)),fts_complete=int(len(fh)==len(req)),distinct=len(pool))
                    if not eligible:continue
                    for first,last in combinations(ranks,2):
                        old=set(rec['arms'][label][first]['whole']);new=set(rec['arms'][label][last]['whole'])
                        c0=len(old)==len(req); c1=len(new)==len(req)
                        for sl in slices:
                            d=pairs[suite,sl,label,first,last]
                            key=('both' if c0 and c1 else 'gain' if c1 else 'loss' if c0 else 'neither')
                            d[key]+=1; d['source_gain']+=len(new-old);d['source_loss']+=len(old-new)
                            if key in ('gain','loss'):
                                deltas[suite,sl,label,first,last].append(dict(qid=qid,change=key,question=query,gained=sorted(new-old),lost=sorted(old-new)))
                trace.write(json.dumps(rec,separators=(',',':'),ensure_ascii=False)+'\n')
    packed=lambda d: {'|'.join(k):v for k,v in d.items()}
    result=dict(selection=scope,totals=packed(counters),paired=packed(pairs),flips=packed(deltas))
    for suite,labels in [('locomo',{'75+25':1526,'80+20':1527}),('lme',{'75+25':470,'80+20':470})]:
        for label,n in labels.items():
            if suite=='lme' and scope=='holdout': n=49
            assert counters[suite,'all',label,'BGE-M3']['complete']==n
    assert counters['locomo','all','75+25','Potion']['complete']==1520
    (target/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:[v['complete'],v['evaluable'],v['whole_messages'],v['gold']] for k,v in result['totals'].items() if '|all|' in k},ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=['local','full','holdout'])
    parser.add_argument('target',type=Path,help='new output directory for summary and question traces')
    args=parser.parse_args()
    run(args.scope,args.target)
