"""Independent recount of study v3: reads only the raw held-out outputs and the local reference, and imports nothing
from this repository. Number parsing is simpler than the study's, so receipt levels are about a point higher.

    python3 -I scripts/recount_v3.py
"""
import json,re,random
from pathlib import Path
R=str(Path(__file__).resolve().parent.parent)+'/'
def load(run):
    return {(k:=json.loads(l))['key']:k['value'] for l in open(f'{R}results/v3/runs/{run}/outputs_heldout.jsonl',encoding='utf-8')}
gold={t:{(d:=json.loads(l))['id']:d['gold'] for l in open(f'{R}reference/{t}/reference.jsonl',encoding='utf-8')} for t in('e2e','banking77','cord')}
def txt(v): return re.sub(r'\s+',' ',str(v or '').strip().lower())
def num(v):
    v=re.sub(r'[.,]\d{2}(?!\d)','',str(v or '')); v=re.sub(r'[^\d]','',v); return v.lstrip('0') or ('0' if v else '')
def ok(t,f,v,g):
    n=num if t=='cord' else txt
    g=[g] if isinstance(g,str) else g
    return n(v)=='' if not g else n(v) in {n(x) for x in g}
def items(t,out):
    d={}
    for k,v in out.items():
        i,f=k.split('::')
        if f not in gold[t][i]: continue
        d.setdefault(i,[]).append(ok(t,f,v,gold[t][i][f]))
    return {i:sum(x)/len(x) for i,x in d.items()}
def boot(x,n=4000):
    r=random.Random(7); m=sorted(sum(r.choices(x,k=len(x)))/len(x) for _ in range(n)); return m[int(.025*n)],m[int(.975*n)]
for var in('natural','planted'):
    pool={}
    for t in('e2e','banking77','cord'):
        if t=='banking77' and var=='planted': continue
        b=items(t,load(f'{t}.heldout.{var}.BASE')); w=items(t,load(f'{t}.heldout.{var}.WR'))
        c={}
        for a in('REFLECT','REFLECT-gate'):
            f=[items(t,load(f'{t}.fold{i}.{var}.{a}.heldout')) for i in(1,2)]
            c[a]={i:(f[0][i]+f[1][i])/2 for i in b}
        for name,o in(('BASE',b),('REFLECT',c['REFLECT']),('REFLECT-gate',c['REFLECT-gate'])):
            d=[w[i]-o[i] for i in b]; pool.setdefault(name,[]).append(d)
            lo,hi=boot(d)
            print(f"{var} {t:10} WR {100*sum(w.values())/len(w):6.2f} vs {name:13}{100*sum(o.values())/len(o):6.2f} diff {100*sum(d)/len(d):+6.2f} [{100*lo:+.2f},{100*hi:+.2f}] helped {sum(x>1e-9 for x in d)} hurt {sum(x<-1e-9 for x in d)} n={len(d)}")
    for name,l in pool.items():
        print(f"{var} ALL (mean of tasks) WR - {name:13} {100*sum(sum(d)/len(d) for d in l)/len(l):+.2f} helped {sum(x>1e-9 for d in l for x in d)} hurt {sum(x<-1e-9 for d in l for x in d)}")
