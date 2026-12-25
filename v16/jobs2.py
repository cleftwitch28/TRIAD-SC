import os, sys, subprocess
P=("willems_fm","grid_m5","grid_fm","serial_fm")
# world models first, then every seed with the rule, then the paper's training for comparison
jobs=[("wm",p,0,"") for p in P]+[("t",p,s,m) for m in ("1","0") for s in range(5) for p in P]
import time
for k,p,s,m in jobs:
    if k=="wm":
        if os.path.exists(f"wm_{p}.pt"): continue
        lock,cmd=f"wm_{p}.lock",[sys.executable,"wm15.py",p]
    else:
        if os.path.exists(f"drl/drl_{p}_s{s}_m{m}.pt"): continue
        while not os.path.exists(f"wm_{p}.pt"): time.sleep(3)
        time.sleep(1); lock,cmd=f"drl/{p}_{s}_{m}.lock",[sys.executable,"-c",f"import happo15m as H; H.train('{p}',{s},80,out='drl',every=10,start=20,tag='_m{m}',log=lambda z: print('m{m}',z,flush=True))"]
    try: os.close(os.open(lock,os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    subprocess.run(cmd,env={**os.environ,"NOCUT":m or "0"},check=True)
