"""Scenario banks and the batched simulator (version 15)."""
import ctypes, os, sys, json
SRC = os.environ.get("TRIAD_SRC", "/home/claude/pkg14/v12_src")   # unpacked kaggle/v14/v12_src.zip
os.environ.setdefault("TRIAD_FM_SNAPSHOT", SRC + "/fm_snapshot"); sys.path.insert(0, SRC)
import numpy as np
_cwd = os.getcwd(); os.chdir(SRC)
import triad.v12_common as VC            # patches the Favorita series of the earlier pools
from triad import core as C, net as N
from triad.pipeline import Pipeline
os.chdir(_cwd)
HERE = os.path.dirname(os.path.abspath(__file__)); W = C.WEEKS; WARM = C.VAE_WARMUP
L = ctypes.CDLL(HERE + "/libsim.so"); I, Dp, Ip = ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
class CEnv(ctypes.Structure):
    _fields_ = [(x, I) for x in ("B", "n", "na", "W")] + [(x, Ip) for x in ("as_", "ac", "al", "aj", "ann", "top", "tl", "ret", "ord")] + \
               [(x, Dp) for x in ("D", "sup", "wp")] + [(x, Ip) for x in ("blk", "stall", "sc")] + [(x, Dp) for x in ("S", "aw", "ca", "ck")] + \
               [(x, Ip) for x in ("wm", "cm")] + [("unit", Dp)] + [(x, Dp) for x in ("inv", "owed", "cb", "P", "X", "oo", "pinv", "y")]
def dp(a): return a.ctypes.data_as(Dp)
def ip(a): return a.ctypes.data_as(Ip)
WARN = dict(recall=0.7, far=1.0, lmin=2, lmax=8, win=12, ptrue=(0.55, 0.95), pfalse=(0.30, 0.75))

class Topo:
    """Arrays of one pipeline's network. Node 0.. as in the package; serial: 0 supplier, 1 distributor, 2 retailer."""
    def __init__(self, name):
        cwd = os.getcwd(); os.chdir(SRC); self.p = Pipeline(name); os.chdir(cwd)
        T = N.serial(3) if self.p.serial else self.p.topo; self.name, self.T, self.n, self.na = name, T, T.n, len(T.arcs); i32 = np.int32
        self.as_ = np.array([a for a, _ in T.arcs], i32); self.ac = np.array([c for _, c in T.arcs], i32); self.al = np.array([T.arc_lead(a, c) for a, c in T.arcs], i32)
        self.aj = np.array([T.suppliers[c].index(a) for a, c in T.arcs], i32); self.ann = np.array([len(T.suppliers[c]) for _, c in T.arcs], i32)
        self.top = np.array([k in T.top for k in range(T.n)], i32); self.tl = np.array([T.top_lead.get(k, C.L) for k in range(T.n)], i32)
        self.ret = np.array([k in T.retail for k in range(T.n)], i32); self.ord = np.array(sorted(range(T.n), key=lambda k: -T.level[k]), i32)
        # mean weekly throughput of every node when orders are split equally (retail demand 10 x its scale)
        mu = np.zeros(T.n)
        for k in self.ord:
            mu[k] = 10.0 * T.demand_scale.get(k, 1.0) if k in T.retail else sum(mu[c] / len(T.suppliers[c]) for c in T.customers[k])
        self.mu = mu; self.unit = mu / 10.0
        self.lead_in = np.array([self.tl[k] if self.top[k] else max(T.arc_lead(s, k) for s in T.suppliers[k]) for k in range(T.n)], float)

def warnings_of(sched, seed):
    """Same generator as envs/triad_env_v12._gen_warnings; returns confidence of the strongest and age of the newest active warning."""
    rng = np.random.default_rng(1_000_003 * (int(seed) + 1) + 7 * len(sched.events)); out = []
    for e in sorted(sched.events, key=lambda e: e.onset):
        if rng.random() < WARN["recall"]:
            lead = int(rng.integers(WARN["lmin"], WARN["lmax"] + 1)); out.append((max(0, int(e.onset) - lead), float(rng.uniform(*WARN["ptrue"]))))
    for _ in range(int(rng.poisson(WARN["far"] * W / 52.0))): out.append((int(rng.integers(0, W)), float(rng.uniform(*WARN["pfalse"]))))
    p, a = np.zeros(W), np.zeros(W); last = np.full(W, -1)
    for tw, c in out:
        e = min(W, tw + WARN["win"]); p[tw:e] = np.maximum(p[tw:e], c); last[tw:e] = np.maximum(last[tw:e], tw)
    a[last >= 0] = (np.arange(W)[last >= 0] - last[last >= 0]) / WARN["win"]
    return p, a

FM_NEW = {}     # seed -> first row of its three series inside a partition of the frozen permutation
def fm_rows(part, seed0, n, start):
    for j in range(n): FM_NEW[seed0 + j] = (part, start + 3 * j)

class Bank:
    """Demand, disruptions and warnings of a list of (demand seed, schedule seed) pairs."""
    def __init__(self, T, seeds, cond="train", sched_of=None, demand_seeds=None):
        self.T, self.seeds = T, list(seeds); n, na, ns = T.n, T.na, len(self.seeds); p = T.p; top = [k for k in range(n) if T.top[k]]; retail = [k for k in range(n) if T.ret[k]]
        self.D = np.zeros((ns, W, n)); self.sup = np.ones((ns, W, n)); self.wp = np.zeros((ns, W)); self.wa = np.zeros((ns, W)); self.blk = np.zeros((ns, W, na), np.int32); self.stall = np.zeros((ns, W, na), np.int32); on = []; self.sched = []
        s_t = 1 + C.SEASON_AMP_MEASURED * np.sin(2 * np.pi * np.arange(W) / 52); cv2 = C.CV_MEASURED ** 2
        for j, s in enumerate(self.seeds):
            sc = sched_of(s) if sched_of else make_sched(p, cond, s); self.sched.append(sc); ds = s if demand_seeds is None else demand_seeds[j]
            mult = np.ones(W)
            for e in sc.events:
                if e.mechanism == "demand_spike": mult[e.onset:e.onset + e.duration] *= 1.0 + C.K_DEMAND * e.severity
                elif e.mechanism == "supplier_outage": self.sup[j, e.onset:e.onset + e.duration, (0 if p.serial else e.target)] = 0.0
                else:
                    a = e.target - 1 if p.serial else e.target; x = int(np.ceil(C.K_LEAD * e.severity)); self.blk[j, e.onset:e.onset + e.duration, a] += x
                    if e.onset < W: self.stall[j, e.onset, a] += x
            if getattr(sc, "extra_lead", 0): self.blk[j] += sc.extra_lead
            if hasattr(sc, "lead"):                       # CaseSchedule: time varying delays, supply and demand factors
                self.blk[j] = 0; self.stall[j] = 0; self.sup[j] = 1.0; mult = np.asarray(sc.demand, float)[:W].copy()
                for a, v in sc.lead.items(): self.blk[j, :, a] = np.asarray(v)[:W].astype(int)
                for k, v in sc.supply.items(): self.sup[j, :, (0 if p.serial else k)] = np.asarray(v)[:W]
            if p.fm is None:
                g = np.random.default_rng(ds).gamma(1 / cv2, 1.0, (W, len(retail)))          # same stream as sample_demand(t, rng) node by node
                for i, k in enumerate(retail): self.D[j, :, k] = g[:, i] * (10.0 * s_t * cv2) * mult * T.T.demand_scale.get(k, 1.0)
            else:
                for i, k in enumerate(retail):
                    row = int(p.fm.rows[FM_NEW[ds][0]][FM_NEW[ds][1] + i]) if ds in FM_NEW else p.fm.row_for(ds, i, len(retail))
                    self.D[j, :, k] = np.tile(p.fm.D[row], 2)[:W] * mult * T.T.demand_scale.get(k, 1.0)
            self.wp[j], self.wa[j] = warnings_of(sc, s); on.append([a for a, _ in C.event_clusters(sc, W)])
        m = max(1, max(len(o) for o in on)); self.on = np.full((ns, m), -1, np.int32)
        for j, o in enumerate(on): self.on[j, :len(o)] = o
        self.f = 0.10 * self.D[:, WARM:].sum(2).mean(1); self.dem = self.D[:, WARM:].sum(2).sum(1)

def make_sched(p, cond, seed):
    held = tuple(m for m in C.ALL_MECHANISMS if m not in C.TRAIN_MECHANISMS)
    if cond == "none": return p.schedule(seed, allowed=C.TRAIN_MECHANISMS, rate=0.0)
    if cond == "lead2":
        sc = p.schedule(seed, allowed=C.TRAIN_MECHANISMS); sc.extra_lead = 2; return sc
    cwd = os.getcwd(); os.chdir(SRC); import evaluate_v12 as EV; os.chdir(cwd)
    return EV.make_sched(p, C, cond, seed, {})

class Sim:
    """B environments = policies x scenarios, all advanced week by week in C."""
    def __init__(self, bank, sc, S, aw=0.0, wm=0, ca=0.0, ck=9.0, cm=0):
        T = bank.T; self.bank, self.T, B = bank, T, len(sc); n, na = T.n, T.na; self.B = B
        f = lambda x: np.ascontiguousarray(np.broadcast_to(np.asarray(x, float), (B,)).copy()); g = lambda x: np.ascontiguousarray(np.broadcast_to(np.asarray(x, np.int32), (B, n)).copy())
        self.k = dict(as_=T.as_, ac=T.ac, al=T.al, aj=T.aj, ann=T.ann, top=T.top, tl=T.tl, ret=T.ret, ord=T.ord, D=bank.D, sup=bank.sup, wp=bank.wp, blk=bank.blk, stall=bank.stall,
                      sc=np.ascontiguousarray(np.asarray(sc, np.int32)), S=np.ascontiguousarray(np.broadcast_to(np.asarray(S, float), (B, n)).copy()), aw=f(aw), ca=f(ca), ck=f(ck), wm=g(wm), cm=g(cm), unit=T.unit,
                      inv=np.full((B, n), 20.0), owed=np.zeros((B, na)), cb=np.zeros((B, n)), P=np.zeros((B, na, 128)), X=np.zeros((B, n, 128)), oo=np.zeros((B, n)), pinv=np.full((B, n), 20.0), y=np.zeros((B, W)))
        self.E = CEnv(B=B, n=n, na=na, W=W, **{k: (ip(v) if v.dtype == np.int32 else dp(v)) for k, v in self.k.items()})
    @property
    def y(self): return self.k["y"]
    def step(self, t, delta=None, rows=None, cost=None, ords=None):
        L.ts_step(ctypes.byref(self.E), t, dp(delta) if delta is not None else None, dp(rows) if rows is not None else None, dp(cost) if cost is not None else None, dp(ords) if ords is not None else None)
    def run(self, X=False):
        c = np.zeros(self.B); x = np.zeros((self.B, W, self.T.n, 11)) if X else None; L.ts_run(ctypes.byref(self.E), dp(c), dp(x) if X else None); return (c, x) if X else c

def metrics(bank, sc, y, ya, clusters=False):
    B = len(sc); on = np.ascontiguousarray(bank.on[sc]); f = np.ascontiguousarray(bank.f[sc]); rl, rc = np.zeros(B), np.zeros(B); cl = np.zeros(on.shape) if clusters else None
    y, ya = np.ascontiguousarray(y), np.ascontiguousarray(ya); L.ts_metrics(B, W, on.shape[1], dp(y), dp(ya), ip(on), dp(f), dp(rl), dp(rc), dp(cl) if clusters else None)
    return (rl, rc, cl) if clusters else (rl, rc)
def fill(bank, sc, y): return 1.0 - np.maximum(np.diff(y[:, WARM:], axis=1), 0).sum(1) / bank.dem[sc]

def evaluate(bank, pols):
    """pols: list of dicts(S, aw, wm, ca, ck, cm); the first one must be the anchor. Returns arrays (policy, scenario)."""
    ns, m = len(bank.seeds), len(pols); out = {k: np.zeros((m, ns)) for k in ("cost", "res_loss", "rec_elig", "fill")}; ys = []
    sc = np.arange(ns); ya = None
    for i, q in enumerate(pols):
        s = Sim(bank, sc, **q); out["cost"][i] = s.run(); ya = s.y.copy() if i == 0 else ya; out["res_loss"][i], out["rec_elig"][i] = metrics(bank, sc, s.y, ya); out["fill"][i] = fill(bank, sc, s.y)
    return out
