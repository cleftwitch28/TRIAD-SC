"""Paired difference between the whole system and the system with one part switched off (last column of Table 16)."""
import json,numpy as np
P=["serial_m5","serial_fm","grid_m5","grid_fm","willems_m5","willems_fm"]; M=('cost','res_loss','rec_elig'); B=4000; g=np.random.default_rng(3); O={}
for lab in('no_wm','no_drl','no_lang'):
    O[lab]={}
    for m in M:
        Pn,Q=[],[]
        for n in P:
            C=np.load(f'results/confirm_{n}.npz'); F=[C[f'DRL{i}__{m}'] for i in range(5)]
            A={'no_wm':lambda:[np.load(f'abl_{n}_raw.npz')[f'g{i}__{m}'] for i in range(5)],'no_drl':lambda:[C[f'B6__{m}']]*5,'no_lang':lambda:[np.load(f'nolang_{n}.npz')[f'g{i}__{m}'] for i in range(5)]}[lab]()
            D=np.array([a-f for a,f in zip(A,F)]); D=D[:,np.isfinite(D).all(0)]; k=100/np.nanmean(C[f'B2__{m}']) if m!='rec_elig' else 1
            Pn.append(D.mean()*k); Q.append(np.array([D[g.integers(0,5,5)].mean(0)[g.integers(0,D.shape[1],D.shape[1])].mean() for _ in range(B)])*k)
        q=np.mean(Q,0); O[lab][m]=[float(np.mean(Pn)),float(np.percentile(q,2.5)),float(np.percentile(q,97.5))]; print(lab,m,[round(x,2) for x in O[lab][m]])
json.dump(O,open('onoff_diff.json','w'))
