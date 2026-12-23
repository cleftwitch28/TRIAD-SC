"""Role-shared HAPPO with the paper's Lagrangian recovery constraint, for networks of any size.

Agents = the four roles (supplier, plant, warehouse, retail). Every site of a role acts with that role's actor
(parameters shared within a role only: HARL, Zhong et al. JMLR 2024, warn that sharing across all agents limits a
method to homogeneous agents). One centralised critic V(s) on the pooled state (env.critic_input) estimates the
team value; GAE on the team reward gives the joint advantage A.

Update (HAPPO's sequential scheme, Kuba et al. ICLR 2022): draw a random order of the roles present; for role r
maximise E[min(rho * M * A, clip(rho, 1 +- eps) * M * A)] over its site-steps, rho = pi_new / pi_old of that site,
M = product of the new/old ratios of the roles already updated at the same (env, week) (clipped to [0.5, 2] for
stability); then multiply M by role r's per-(env, week) ratio product. Critic: Huber loss on normalised returns.
Lambda (dual variable): after each iteration, lambda <- clip(lambda + eta * (P - (1 - m) B) / B, 0, 100), P / B =
recovery cost of the policy / of B2 on the same episodes, m = 0.05 (the paper's v14 setting).
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import env as E
from . import features as FT

DEV = torch.device("cpu")


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class RoleActors(nn.Module):
    def __init__(self, p0=0.6):
        super().__init__()
        self.nets = nn.ModuleList([mlp(E.OBS_DIM, E.ACTION_DIM) for _ in range(E.N_ROLES)])
        self.norm = nn.LayerNorm(E.OBS_DIM)
        # residual zero-init as the paper (TRIAD_RES_INIT_P): P(no correction) = p0 at the start
        b = float(np.log((E.ACTION_DIM - 1) * p0 / (1 - p0)))
        for n in self.nets:
            nn.init.zeros_(n[-1].weight); nn.init.zeros_(n[-1].bias)
            with torch.no_grad():
                n[-1].bias[E.ACTION_DIM // 2] = b

    def logits(self, obs, roles):
        x = self.norm(obs)
        out = torch.zeros(len(obs), E.ACTION_DIM)
        for r in range(E.N_ROLES):
            m = roles == r
            if m.any():
                out[m] = self.nets[r](x[m])
        return out


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(E.CRITIC_DIM)
        self.net = mlp(E.CRITIC_DIM, 1, 256)

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)


class Trainer:
    def __init__(self, pool, uvae, n_envs=8, weeks=300, lr=3e-4, lr_c=3e-4, ent=0.003, eps=0.2, epochs=5,
                 margin=0.05, eta=1.0, lam0=1.0, gamma=0.95, gae=0.95, seed=0, train_seeds=(0, 280)):
        self.pool, self.u = pool, uvae
        self.n_envs, self.weeks = n_envs, weeks
        self.actors, self.critic = RoleActors(), Critic()
        self.opt_a = torch.optim.Adam(self.actors.parameters(), lr=lr, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr_c, eps=1e-5)
        self.ent, self.eps, self.epochs = ent, eps, epochs
        self.margin, self.eta, self.lam = margin, eta, lam0
        self.gamma, self.gae = gamma, gae
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.train_seeds = train_seeds
        self.ret_rms = [0.0, 1.0, 1e-4]          # running mean, var, count of returns
        self.it, self.log = 0, []

    # ---------------- rollout
    def _new_envs(self):
        envs = []
        for _ in range(self.n_envs):
            nw = self.pool[int(self.rng.integers(len(self.pool)))]
            s = int(self.rng.integers(*self.train_seeds))
            envs.append(E.NetEnv(nw, s, self.weeks, train=True))
        return envs

    @torch.no_grad()
    def rollout(self):
        envs = self._new_envs()
        T = self.weeks
        buf = {"obs": [], "roles": [], "act": [], "logp": [], "cin": [], "rew": [], "env_of": []}
        roles = np.concatenate([e.roles for e in envs])
        env_of = np.concatenate([np.full(e.n, i) for i, e in enumerate(envs)])
        for t in range(T):
            obs = E.observe(envs, self.u)
            cin = E.critic_input(obs, envs)
            o = torch.from_numpy(np.concatenate(obs))
            lg = self.actors.logits(o, torch.from_numpy(roles))
            dist = torch.distributions.Categorical(logits=lg)
            a = dist.sample()
            lp = dist.log_prob(a)
            an, i = a.numpy(), 0
            team = np.zeros(len(envs), np.float32)
            for j, e in enumerate(envs):
                rew, c, done = e.step(an[i:i + e.n]); i += e.n
                team[j] = (rew.mean() - self.lam * c) / (1 + self.lam)
            buf["obs"].append(o); buf["act"].append(a); buf["logp"].append(lp); buf["cin"].append(cin)
            buf["rew"].append(team)
        cin_T = E.critic_input(E.observe(envs, self.u), envs)
        stats = {"P": sum(e.rc.total for e in envs), "B": sum(e.anchor_rc or 0 for e in envs),
                 "cost": float(np.mean([e.cost / T for e in envs])), "nets": [e.n for e in envs]}
        return buf, roles, env_of, cin_T, stats

    # ---------------- update
    def update(self, buf, roles, env_of, cin_T):
        T, nE = len(buf["rew"]), self.n_envs
        cin = torch.from_numpy(np.stack(buf["cin"]))                  # (T, nE, D)
        rew = np.stack(buf["rew"])                                     # (T, nE)
        with torch.no_grad():
            v = self.critic(cin).numpy() * np.sqrt(self.ret_rms[1]) + self.ret_rms[0]
            vT = self.critic(torch.from_numpy(cin_T)).numpy() * np.sqrt(self.ret_rms[1]) + self.ret_rms[0]
        adv = np.zeros_like(rew); last = np.zeros(nE)
        for t in reversed(range(T)):
            nv = vT if t == T - 1 else v[t + 1]
            delta = rew[t] + self.gamma * nv - v[t]
            last = delta + self.gamma * self.gae * last
            adv[t] = last
        ret = adv + v
        # running return normalisation (as Liu's ValueNorm)
        b_mean, b_var, b_n = ret.mean(), ret.var(), ret.size
        m, var, n = self.ret_rms
        d = b_mean - m; tot = n + b_n
        m2 = m + d * b_n / tot
        var2 = (var * n + b_var * b_n + d ** 2 * n * b_n / tot) / tot
        self.ret_rms = [m2, var2, tot]
        ret_n = torch.from_numpy(((ret - m2) / np.sqrt(var2 + 1e-8)).astype(np.float32))
        A = torch.from_numpy(((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32))   # (T, nE)

        obs = torch.cat(buf["obs"]); act = torch.cat(buf["act"]); lp_old = torch.cat(buf["logp"])
        S = len(roles)
        r_all = torch.from_numpy(np.tile(roles, T)); e_all = torch.from_numpy(np.tile(env_of, T))
        t_all = torch.arange(T).repeat_interleave(S)
        A_site = A[t_all, e_all]
        M = torch.ones(T, nE)
        order = [r for r in self.rng.permutation(E.N_ROLES) if (roles == r).any()]
        for r in order:
            m = r_all == r
            o_r, a_r, lp_r, A_r = obs[m], act[m], lp_old[m], A_site[m]
            tr, er = t_all[m], e_all[m]
            rr = torch.full((int(m.sum()),), r)
            for _ in range(self.epochs):
                lg = self.actors.logits(o_r, rr)
                dist = torch.distributions.Categorical(logits=lg)
                rho = torch.exp(dist.log_prob(a_r) - lp_r)
                fac = M[tr, er].clamp(0.5, 2.0)
                s1, s2 = rho * fac * A_r, torch.clamp(rho, 1 - self.eps, 1 + self.eps) * fac * A_r
                loss = -torch.min(s1, s2).mean() - self.ent * dist.entropy().mean()
                self.opt_a.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.actors.parameters(), 0.5); self.opt_a.step()
            with torch.no_grad():
                lg = self.actors.logits(o_r, rr)
                rho = torch.exp(torch.distributions.Categorical(logits=lg).log_prob(a_r) - lp_r)
                # product over all sites of role r at the same (week, env)
                logsum = torch.zeros(T, nE).index_put_((tr, er), torch.log(rho.clamp_min(1e-6)), accumulate=True)
                M = M * torch.exp(logsum)
        for _ in range(self.epochs):
            vl = nn.functional.huber_loss(self.critic(cin), ret_n, delta=10.0)
            self.opt_c.zero_grad(); vl.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5); self.opt_c.step()
        return float(vl.detach())

    def dual(self, P, B):
        if B > 0:
            e = (P - (1 - self.margin) * B) / B
            self.lam = float(np.clip(self.lam + self.eta * e, 0.0, 100.0))
            return e
        return 0.0

    # ---------------- loop, checkpoints, resume
    def state(self):
        return {"actors": self.actors.state_dict(), "critic": self.critic.state_dict(),
                "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(), "lam": self.lam,
                "ret_rms": self.ret_rms, "it": self.it, "rng": self.rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "log": self.log}

    def load(self, st, weights_only=False):
        self.actors.load_state_dict(st["actors"]); self.critic.load_state_dict(st["critic"])
        if not weights_only:
            self.opt_a.load_state_dict(st["opt_a"]); self.opt_c.load_state_dict(st["opt_c"])
            self.lam, self.ret_rms, self.it = st["lam"], st["ret_rms"], st["it"]
            self.rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"]); self.log = st["log"]

    def run(self, out_dir, seconds, ckpt_every=20, log=print):
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        t0, last_save = time.time(), time.time()
        while time.time() - t0 < seconds:
            ti = time.time()
            buf, roles, env_of, cin_T, st = self.rollout()
            vl = self.update(buf, roles, env_of, cin_T)
            e = self.dual(st["P"], st["B"])
            self.it += 1
            row = {"it": self.it, "cost_week": round(st["cost"], 2), "rec_pol": st["P"], "rec_b2": st["B"],
                   "lambda": round(self.lam, 4), "e": round(e, 4), "vloss": round(vl, 4),
                   "sec": round(time.time() - ti, 1), "nets": st["nets"]}
            self.log.append(row)
            log(json.dumps(row))
            if self.it % ckpt_every == 0:
                torch.save(self.actors.state_dict(), out / f"actors_it{self.it:05d}.pt")
            if time.time() - last_save > 600:
                self._save(out); last_save = time.time()
        self._save(out)
        torch.save(self.actors.state_dict(), out / f"actors_it{self.it:05d}.pt")
        torch.save(self.actors.state_dict(), out / "actors_last.pt")

    def _save(self, out):
        tmp = out / "state.tmp"
        torch.save(self.state(), tmp); os.replace(tmp, out / "state.pt")
