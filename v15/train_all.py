"""Trains the 30 residual policies (6 pipelines x 5 seeds) with fixed settings; two workers share the list."""
import sys, os
import happo15 as H
ITERS = 80
jobs = [(p, s) for s in range(5) for p in ("willems_m5", "willems_fm", "grid_m5", "grid_fm", "serial_m5", "serial_fm")]
os.makedirs(H.HERE + "/drl", exist_ok=True)
for p, s in jobs:
    lock = f"{H.HERE}/drl/{p}_s{s}.lock"
    try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    H.train(p, s, ITERS, out=H.HERE + "/drl", every=10, start=20, log=lambda m: print(m, flush=True))
