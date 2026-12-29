"""Rule ablation on the confirmation scenarios: B6 with one element removed, other parameters unchanged."""
import json
from simlib import *
import eval15 as E, numpy as np
out={}
for name in E.PIPES:
    T=Topo(name); r=E.rule_of(name); bank=Bank(T,range(54000,54500 if T.p.fm is not None else 55000)); P=E.policies(T,r)
    b6=P['B6']; Q=[P['B2'],b6,P['B5'],{k:v for k,v in b6.items() if k not in('aw','wm')},dict(b6,S=[r['B0']]*T.n),P['B0']]; N=['B2','B6','no_catch','no_warn','one_level','B0']
    e=evaluate(bank,Q); C=np.load(f'results/confirm_{name}.npz'); chk=max(np.nanmax(abs(e[m][i]-C[f'{k}__{m}'])) for i,k in((0,'B2'),(1,'B6'),(2,'B5'),(5,'B0')) for m in('cost','res_loss','rec_elig'))
    np.savez_compressed(f'static_{name}.npz',**{f'{n}__{m}':e[m][i] for i,n in enumerate(N) for m in('cost','res_loss','rec_elig')})
    print(name,'max diff from stored confirmation',f'{chk:.1e}',{n:(round(100*(e['cost'][i].mean()/e['cost'][1].mean()-1),2),round((e['res_loss'][i]-e['res_loss'][1]).mean(),2),round(float(np.nanmean(e['rec_elig'][i]-e['rec_elig'][1])),2)) for i,n in enumerate(N)},flush=True)
