"""Selection by the v15 guard, then scoring of the ablated learned policies on the v15 confirmation scenarios."""
import sys,os,json,numpy as np,torch
v,names=sys.argv[1],sys.argv[2:]; os.environ['ABL']=v
from simlib import *
import eval15 as E, happo_abl as H
torch.set_num_threads(1)
for name in names:
    T=Topo(name); r=E.rule_of(name); wm=H.WM(name); run=H.Runner(T,wm,r); sel=Bank(T,list(range(280,320))+list(range(60000,60200))); bank=Bank(T,range(54000,54500 if T.p.fm is not None else 55000)); sc=np.arange(len(bank.seeds))
    C_=np.load(f'results/confirm_{name}.npz'); s=Sim(bank,sc,**run.b2); s.run(); yb=s.y.copy(); out={}; pick=[]
    for i in range(5):
        d=torch.load(f'drl_abl/drl_{name}_s{i}_{v}.pt' if v!='full' else f'drl/drl_{name}_s{i}.pt',weights_only=False); R=H.score(T,wm,r,sel,[H.load_actors(a) for _,a in d['ckpts']]); b6=float(np.nanmean(R[1][2]))
        tab=[(0,float(np.mean(R[1][0])),b6)]+[(int(d['ckpts'][j][0]),float(np.mean(x[0])),float(np.nanmean(x[2]))) for j,x in enumerate(R[2:])]
        ok=[t for t in tab if t[2]<=b6+0.25+1e-9]; it=min(ok,key=lambda t:t[1])[0]; pick.append((it,len(ok)-1,len(tab)-1))
        for tag,k in (('g',it),('last',80)):
            if k==0:
                for m in ('cost','res_loss','rec_elig'): out[f'{tag}{i}__{m}']=C_[f'B6__{m}']
                continue
            o=run.play(bank,sc,H.load_actors(dict(d['ckpts'])[k]),False); rl,rc=metrics(bank,sc,o['y'],yb); out[f'{tag}{i}__cost'],out[f'{tag}{i}__res_loss'],out[f'{tag}{i}__rec_elig']=o['cost'],rl,rc
    np.savez_compressed(f'abl_{name}_{v}.npz',**out); json.dump(pick,open(f'abl_{name}_{v}.json','w')); m={}
    for ref in ('DRL','B6'):
        for k in ('cost','res_loss','rec_elig'):
            D=[out[f'g{i}__{k}']-C_[(f'DRL{i}' if ref=='DRL' else 'B6')+f'__{k}'] for i in range(5)]; h=E.hboot(D); f=100/np.mean([C_[(f'DRL{i}' if ref=='DRL' else 'B6')+'__cost'].mean() for i in range(5)]) if k=='cost' else 1
            m[f'{ref}_{k}']=[round(h[x]*f,3) for x in ('mean','lo','hi','up95')]
    print(name,v,'chosen (iteration, allowed, saved)',pick,m,flush=True); json.dump(m,open(f'sum_{name}_{v}.json','w'))
