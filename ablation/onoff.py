"""Whole system with one of its three models switched off, on the first confirmation scenarios (descriptive).
no language layer: no warning reaches the rule or the learned policy (confidence and age 0); nothing is retrained."""
import os,json,numpy as np,torch
os.environ['ABL']='full'
from simlib import *
import eval15 as E, happo_abl as H
torch.set_num_threads(2); ch=json.load(open('results/chosen.json')); M=('cost','res_loss','rec_elig')
for n in E.PIPES:
    T=Topo(n); r=E.rule_of(n); wm=H.WM(n); run=H.Runner(T,wm,r); bank=Bank(T,range(54000,54500 if T.p.fm is not None else 55000)); sc=np.arange(len(bank.seeds))
    s=Sim(bank,sc,**run.b2); s.run(); yb=s.y.copy(); C_=np.load(f'results/confirm_{n}.npz'); S=np.load(f'static_{n}.npz'); out={}
    wp,wa=bank.wp.copy(),bank.wa.copy(); bank.wp[:]=0; bank.wa[:]=0
    for i in range(5):
        it=ch[n][i]['it']
        if it==0: v=[S[f'no_warn__{m}'] for m in M]
        else:
            d=torch.load(f'drl/drl_{n}_s{i}.pt',weights_only=False); o=run.play(bank,sc,H.load_actors(dict(d['ckpts'])[it]),False); v=[o['cost'],*metrics(bank,sc,o['y'],yb)]
        for m,x in zip(M,v): out[f'g{i}__{m}']=x
    np.savez_compressed(f'nolang_{n}.npz',**out); print(n,[round(float(np.nanmean([out[f'g{i}__{m}'] for i in range(5)])),2) for m in M],[round(float(np.nanmean([C_[f'DRL{i}__{m}'] for i in range(5)])),2) for m in M],flush=True)
B=4000; g=np.random.default_rng(0)
def reps(A,R):   # A: list of 5 seed arrays (or 1), R: B2 ; returns point and bootstrap replicates
    k=len(A); D=np.array([a-R for a in A]); D=D[:,np.isfinite(D).all(0)]; q=np.empty(B)
    for b in range(B): q[b]=D[g.integers(0,k,k)].mean(0)[g.integers(0,D.shape[1],D.shape[1])].mean()
    return D.mean(),q
F={}
for lab in ('full','no_wm','no_drl','no_lang','none'):
    F[lab]={}
    for m in M:
        P,Q=[],[]
        for n in E.PIPES:
            C_=np.load(f'results/confirm_{n}.npz'); R=C_[f'B2__{m}']; z=lambda f:np.load(f); 
            A={'full':lambda:[C_[f'DRL{i}__{m}'] for i in range(5)],'no_wm':lambda:[z(f'abl_{n}_raw.npz')[f'g{i}__{m}'] for i in range(5)],'no_drl':lambda:[C_[f'B6__{m}']],'no_lang':lambda:[z(f'nolang_{n}.npz')[f'g{i}__{m}'] for i in range(5)],'none':lambda:[z(f'static_{n}.npz')[f'no_warn__{m}']]}[lab]()
            p,q=reps(A,R); f=100/np.nanmean(R) if m!='rec_elig' else 1; P.append(p*f); Q.append(q*f)
        q=np.mean(Q,0); F[lab][m]=dict(mean=float(np.mean(P)),lo=float(np.percentile(q,2.5)),hi=float(np.percentile(q,97.5)),each=[round(float(x),2) for x in P])
    print(lab,{m:(round(v['mean'],2),round(v['lo'],2),round(v['hi'],2),v['each']) for m,v in F[lab].items()},flush=True)
json.dump(F,open('onoff.json','w'),indent=1)
