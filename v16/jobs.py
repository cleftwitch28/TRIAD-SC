import os, sys, subprocess
import itertools
jobs=[(p,s,m) for p in ("serial_m5","willems_m5") for s in range(5) for m in ("0","1")]
os.makedirs("drl",exist_ok=True)
for p,s,m in jobs:
    try: os.close(os.open(f"drl/{p}_{s}_{m}.lock",os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    subprocess.run([sys.executable,"-c",f"import happo15m as H; H.train('{p}',{s},80,out='drl',every=10,start=20,tag='_m{m}',log=lambda z: print('m{m}',z,flush=True))"],env={**os.environ,"NOCUT":m},check=True)
