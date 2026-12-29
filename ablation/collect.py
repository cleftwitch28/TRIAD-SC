import json,numpy as np
from rules import boot
import eval15 as E
P=E.PIPES; M=('cost','res_loss','rec_elig'); T={}
def put(comp,name,A,B,multi):
    """A = without the component, B = reference; lists of arrays per seed (or one array)."""
    for m in M:
        f=100/np.mean([b['cost'].mean() for b in B]) if m=='cost' else 1; D=[a[m]-b[m] for a,b in zip(A,B)]
        h=E.hboot(D) if multi else boot(D[0]); T.setdefault(comp,{}).setdefault(name,{})[m]=[h[k]*f for k in('mean','lo','hi')]
g=lambda z,k:{m:z[f'{k}__{m}'] for m in M}
al={}
ch=json.load(open('results/chosen.json'))
for n in P:
    S=np.load(f'static_{n}.npz'); C=np.load(f'results/confirm_{n}.npz')
    for comp,k in(('levels','one_level'),('warn','no_warn'),('catch','no_catch')): put(comp,n,[g(S,k)],[g(S,'B6')],False)
    full=[g(C,f'DRL{i}') for i in range(5)]; put('learn',n,[g(C,'B6')]*5,full,True)
    for v in('raw','nolim'): z=np.load(f'abl_{n}_{v}.npz'); put(v,n,[g(z,f'g{i}') for i in range(5)],full,True)
    z=np.load(f'abl_{n}_nolim.npz'); last=np.nanmean([np.nanmean(z[f'last{i}__rec_elig'])-np.nanmean(C['B6__rec_elig']) for i in range(5)])
    a=[sum(t['rec']<=ch[n][i]['table'][0]['rec']+.25+1e-9 for t in ch[n][i]['table'][1:]) for i in range(5)]
    al[n]=dict(full=(sum(a),sum(c['it']==0 for c in ch[n])),raw=(sum(x[1] for x in json.load(open(f'abl_{n}_raw.json'))),sum(x[0]==0 for x in json.load(open(f'abl_{n}_raw.json')))),nolim=(sum(x[1] for x in json.load(open(f'abl_{n}_nolim.json'))),sum(x[0]==0 for x in json.load(open(f'abl_{n}_nolim.json')))),last_nolim_rec=round(float(last),2))
J=json.load(open('../v16/results16/confirm_v16.json')); print(list(J)[:7],list(J['serial_m5'])[:14] if isinstance(J['serial_m5'],dict) else ''); 
json.dump(T,open('table.json','w'),indent=1)
for c in T:
    for m in M: print(c,m,' '.join(f"{T[c][n][m][0]:+.2f}[{T[c][n][m][1]:+.2f},{T[c][n][m][2]:+.2f}]" for n in P))
print(json.dumps(al)); print({v:(sum(al[n][v][0] for n in P),sum(al[n][v][1] for n in P)) for v in('full','raw','nolim')})
k=J['serial_m5']; print(json.dumps(k)[:700])
