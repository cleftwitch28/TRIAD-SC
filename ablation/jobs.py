import os,sys
var=[('raw','nolim')]
P=("serial_fm","grid_fm","willems_fm","serial_m5","grid_m5","willems_m5"); os.makedirs('drl_abl',exist_ok=True)
for p in P:
  for s in range(5):
    for v in ('raw','nolim'):
      f=f'drl_abl/{p}_{v}_s{s}'
      if os.path.exists(f'drl_abl/drl_{p}_s{s}_{v}.pt'): continue
      try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
      except FileExistsError: continue
      os.system(f"ABL={v} {sys.executable} -c \"import happo_abl as H; H.train('{p}',{s},80,out='drl_abl',every=10,start=20,tag='_{v}',log=lambda m: print('{v}',m,flush=True))\" >> log{sys.argv[1]}.txt 2>&1")
