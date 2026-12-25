"""Generate a fail-closed compact runtime route using calibration only."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import sys,csv,json,math,random,hashlib
here=Path(__file__).resolve().parent
NAMES={0:'prior',1:'pair',2:'pair+gain-panel',3:'signed-dictionary',4:'sign-tbl+gain-panel',5:'generated+sign-tbl+gain-panel',101:'repack',201:'whole'}
def read(path):
    cells=defaultdict(lambda:defaultdict(dict))
    with path.open() as f:
        for r in csv.DictReader(f):
            assert r['differences']=='0' and float(r['us'])>0
            g=cells[(int(r['kind']),int(r['n']),int(r['p']))][r['tensor'],int(r['trial'])]
            i=int(r['id']);assert i not in g
            g[i]=float(r['us'])
    return cells
def prior(a):return a.get(-1,a[0])
def choose(cells):
    plans=[]
    for (k,n,p),trials in sorted(cells.items()):
        rows=list(trials.values())
        schedules=sorted(i for i in rows[0] if 1<=i<=5)
        def describe(i):
            vals=[prior(a)/a[i] for a in rows]
            return dict(id=i,method=NAMES[i],ratio=median(vals),wins=sum(y>1 for y in vals),count=len(vals))
        options=[describe(i) for i in schedules]
        qualified=[v for v in options if v['ratio']>=1.05 and v['wins']>=.65*v['count']]
        # Prefer simple code when its paired ratio is within 2% of the highest.
        peak=max((v['ratio'] for v in qualified),default=1)
        choice=next((v['id'] for v in qualified if v['ratio']>=peak*.98),0)
        plans.append(dict(kind=k,n=n,p=p,selection=choice,recipe=NAMES[choice],scratch_bytes=p*n*(65 if choice>1 else 64)//64 if choice else 0,options=options))
    return plans
def header(plans):
    lines=['#pragma once','// Frozen calibration. Expects externally checked ISA and immutable operation lifetime.',
        'namespace nextcpu {','inline int select(int kind,int n,int width){']
    for rec in plans:
        if rec['selection']:lines.append('    if(kind=={kind} && n=={n} && width=={p})return {selection};'.format(**rec))
    lines+=['    return 0;','}','}']
    return '\n'.join(lines)+'\n'
def freeze(cal,out):
    plans=choose(read(cal/'trials.csv'));assert len(plans)==36
    payload=dict(version=1,target='M3 arm64 dotprod i8mm',fallback='CPU-joint then Atomic',persistent_extra_weight_bytes=0,
            per_worker_panel_reserved_bytes=324608,layouts='native IQ rows, aligned Q8_K, FP32 [P,pitch]',guards=['worker reset at every matmul','even positive rows','2D contiguous input','ISA','exact width','scratch available'],
            training_sha256=hashlib.sha256((cal/'trials.csv').read_bytes()).hexdigest(),plans=plans)
    out.mkdir(exist_ok=True)
    with (out/'choices.h').open('x') as f:f.write(header(plans))
    with (out/'plan.json').open('x') as f:json.dump(payload,f,indent=2);f.write('\n')
    print(header(plans))
if __name__=='__main__':freeze(Path(sys.argv[1]),Path(sys.argv[2]))
