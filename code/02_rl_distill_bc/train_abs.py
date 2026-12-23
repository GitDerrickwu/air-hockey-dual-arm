"""Two independent MLPs, one per arm, each giving its mallet target directly (SAC).

python -u train_abs.py --out runs/abs1 --steps 1500000 --init runs/distill_base.pt

Architecture as train_duel.py (learner + collection workers + eval worker).  Both arms learn
at the same time, each from its own transitions into its own replay buffer, so each arm's
opponent is the other arm's current network.  The networks start from --init (the regressed
copy of the hand-written controller, distill.py) and pay a penalty for straying from it that
is balanced against the critic's pull, so that they sit about --dev0 from it at first and
--dev1 after --bc-anneal of the run.  The actors only move
after --critic-warm critic-only updates and learn more slowly than the critics; neither the
exploration noise nor the entropy weight is learned.  The exploration noise is an
Ornstein-Uhlenbeck process (--noise-tau): a return needs the mallet within a few centimetres
of the puck, so white noise of that size wrecks the strike while smaller noise never tries
another place.
Create the file <out>/STOP to end a run cleanly.
"""
import argparse
import faulthandler
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

ROOT = os.environ.get("AH_ROOT", "/data/home/ah")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from abs_ctl import KIN_DIM, base_action, fan_xy, puck_from_obs  # noqa: E402
from train_duel import (ACT_DIM, ReplayBuffer, SAC, actor_sd, err_info, limit_threads, make_actor,  # noqa: E402
                        recv, request, respawn, spawn, stop, summarize)

TAGS = ("right", "left")


def sample_nstep(buf, batch, n, gamma):
    """Start states, n-step discounted returns, the state n steps later and whether the
    episode ended within those steps (then the return is complete and nothing is bootstrapped)."""
    idx = np.random.randint(0, buf.size, size=batch)
    ret = np.zeros(batch, dtype=np.float32)
    disc = np.ones(batch, dtype=np.float32)
    nxt = idx.copy()
    fin = np.zeros(batch, dtype=np.float32)
    for _ in range(n):
        ret += disc * buf.rew[nxt] * (1.0 - fin)
        disc *= gamma
        ended = buf.done[nxt] > 0.5
        fin = np.maximum(fin, ended.astype(np.float32))
        nxt = np.where(ended, nxt, (nxt + 1) % buf.cap)
    return idx, ret, nxt, fin


class SACBC(SAC):
    """SAC with n-step returns.  The critic is updated as usual; the actor is updated in one of
    two ways, and in both pays for straying from the hand-written controller's action a_base:
      "awr": moves towards the actions that were actually taken, weighted by how much the
             critic prefers them to the actor's own mean action (advantage-weighted regression);
      "dpg": follows the critic's gradient at actions sampled around its mean (SAC's actor loss).
    A strike needs the mallet within centimetres of the puck, so the critic is only reliable
    where data lies: "awr" never leaves the data, "dpg" can be led by its errors outside."""

    def __init__(self, obs_dim, lr=3e-4, n=5, actor="awr", beta=0.3):
        super().__init__(obs_dim, lr=lr)
        self.n, self.actor_kind, self.beta = n, actor, beta
        self.sens_ema = None        # running mean of how much Q differs between actions

    def update(self, batch, a_base, dev_allow, update_actor=True):
        s, a, r, s2, d = [torch.tensor(x, dtype=torch.float32) for x in batch]
        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            target = r + (self.gamma ** self.n) * (1 - d) * (
                torch.min(self.q1_target(s2, a2), self.q2_target(s2, a2)) - self.alpha() * logp2)
        q1v, q2v = self.q1(s, a), self.q2(s, a)
        q_loss = ((q1v - target) ** 2).mean() + ((q2v - target) ** 2).mean()
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()
        if not update_actor:
            return float(q_loss.detach()), 0.0, float(q1v.detach().abs().mean()), self.sens_ema or 0.0, 0.0
        mu, ls = self.actor.forward(s)
        std = ls.exp()
        bc_w = 0.0
        if self.actor_kind == "awr":
            with torch.no_grad():
                mu_a = torch.tanh(mu)
                adv = torch.min(self.q1(s, a), self.q2(s, a)) - torch.min(self.q1(s, mu_a), self.q2(s, mu_a))
                self.sens_ema = float(adv.abs().mean()) if self.sens_ema is None else                     0.99 * self.sens_ema + 0.01 * float(adv.abs().mean())
                w = torch.exp(torch.clamp(adv / self.beta, -3.0, 3.0))
                w = w / w.mean()
            z = torch.atanh(torch.clamp(a, -0.9995, 0.9995))
            logp = (-0.5 * ((z - mu) / std) ** 2 - ls).sum(1) - torch.log(1 - a ** 2 + 1e-6).sum(1)
            pi_loss = -(w * logp).mean()
            if a_base is not None:    # at dev_allow from the controller the penalty pulls as hard
                bc_w = 1.0 / (2.0 * float(std.mean()) * dev_allow)   # as the weighted actions do
        else:
            a_new, logp = self.actor.sample(s)
            q = torch.min(self.q1(s, a_new), self.q2(s, a_new))
            self.sens_ema = float(q.abs().mean()) if self.sens_ema is None else                 0.99 * self.sens_ema + 0.01 * float(q.abs().mean())
            pi_loss = (self.alpha() * logp - q).mean()
            if a_base is not None:
                # the critic pulls with about sens_ema per unit of action, the penalty pushes
                # back with 2 * w * deviation: the balance lies dev_allow from the controller
                grad = torch.autograd.grad(q.sum(), a_new, retain_graph=True)[0].abs().mean()
                bc_w = float(grad) / (2.0 * dev_allow)
        if a_base is not None:
            pi_loss = pi_loss + bc_w * ((torch.tanh(mu) - a_base) ** 2).sum(1).mean()
        self.actor_opt.zero_grad()
        pi_loss.backward()
        self.actor_opt.step()
        return (float(q_loss.detach()), float(pi_loss.detach()), float(q1v.detach().abs().mean()),
                self.sens_ema, bc_w)


def abs_summarize(rows):
    s = summarize(rows)
    good = [r for r in rows if not r.get("error")]
    s["left_returns"] = float(np.mean([r["left_returns"] for r in good])) if good else 0.0
    s["lost_right"] = int(sum(1 for r in good if r.get("failed_side") == "right"))
    s["lost_left"] = int(sum(1 for r in good if r.get("failed_side") == "left"))
    return s


def make_env(cfg, seed):
    from duel_gym_sp import DuelGymSP
    return DuelGymSP(seed=seed, obs_mode="kin", action_mode="absolute", ema_alpha=cfg.get("ema", 1.0),
                     slew=cfg.get("slew", 0.0))


def make_nets():
    return {tag: make_actor(KIN_DIM) for tag in TAGS}


# ------------------------------------------------------------------ workers
def abs_worker_main(conn, wid, cfg, seed):
    built = 0
    try:
        limit_threads()
        import torch
        from duel_gym_sp import TAGS as tags
        env = make_env(cfg, seed)
        nets = make_nets()
        conn.send(("ready",))
        gen = torch.Generator().manual_seed(seed * 7919 + 1)
        theta = math.exp(-0.04 / cfg["noise_tau"])          # Ornstein-Uhlenbeck noise on the action
        noise = {}

        def policy(tag):
            def f(o):
                with torch.no_grad():
                    mu, ls = nets[tag](torch.tensor(o, dtype=torch.float32).reshape(1, -1))
                    # the exploration noise keeps its direction for about noise_tau seconds, so the
                    # mallet really tries other places instead of jittering around one target
                    noise[tag] = theta * noise[tag] + math.sqrt(1.0 - theta * theta) * ls.exp() * torch.randn(
                        1, ACT_DIM, generator=gen)
                    a = torch.tanh(mu + noise[tag])
                return a.squeeze(0).numpy()

            return f

        while True:
            msg = conn.recv()
            if msg[0] == "close":
                conn.send(("closed",))
                return
            req_id, sds, n_ep, seed0 = msg[1:]
            for tag in tags:
                nets[tag].load_state_dict(sds[tag])
            pol = {tag: policy(tag) for tag in tags}
            out = []
            for i in range(n_ep):
                last = None
                for attempt in range(3):
                    try:
                        env.reset(seed0 + i)
                        for tag in tags:
                            noise[tag] = torch.zeros(1, ACT_DIM)
                        built += 1
                        tr_r, tr_l, info = env.collect(pol, record=True)
                        out.append((tr_r, tr_l, info))
                        last = None
                        break
                    except Exception as exc:  # retry the seed; a broken scene is left to the learner
                        last = exc
                        print("WORKER %d seed %d attempt %d failed: %r" % (wid, seed0 + i, attempt, exc),
                              file=sys.stderr, flush=True)
                if last is not None:
                    out.append((None, None, err_info(last)))
            conn.send(("episodes", req_id, out, built >= cfg["recycle"]))
            if built >= cfg["recycle"] or all(tr is None for tr, _, _ in out):
                return
    except EOFError:
        return


def abs_eval_worker_main(conn, cfg, seed):
    built = 0
    try:
        limit_threads()
        import torch
        from abs_ctl import base_from_obs
        env = make_env(cfg, seed)
        nets = make_nets()
        conn.send(("ready",))
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                conn.send(("closed",))
                return
            req_id, sds, seeds, mode = msg[1:]
            for tag in TAGS:
                if sds is not None:
                    nets[tag].load_state_dict(sds[tag])

            def det(tag):
                def f(o):
                    with torch.no_grad():
                        mu, _ = nets[tag](torch.tensor(o, dtype=torch.float32).reshape(1, -1))
                    return torch.tanh(mu).squeeze(0).numpy()

                return f

            # "both": each arm its network; "right"/"left": that arm's network against the
            # hand-written controller on the other side; "fanbase": the controller on both.
            pol = {"both": {t: det(t) for t in TAGS}, "right": {"right": det("right"), "left": base_from_obs},
                   "left": {"right": base_from_obs, "left": det("left")},
                   "fanbase": {"right": base_from_obs, "left": base_from_obs}}[mode]
            rows = []
            for s in seeds:
                try:
                    env.reset(s)
                    built += 1
                    _, _, info = env.collect(pol, record=False)
                except Exception as exc:
                    print("EVAL worker seed %d failed: %r" % (s, exc), file=sys.stderr, flush=True)
                    info = err_info(exc)
                info["seed"] = s
                rows.append(info)
            conn.send(("evalres", req_id, rows, mode))
            if built >= cfg["recycle"]:
                return
    except EOFError:
        return


def load_ckpt(sacs, ck):
    for tag in TAGS:
        for name in ("actor", "q1", "q2", "q1_target", "q2_target", "actor_opt", "q_opt", "alpha_opt"):
            getattr(sacs[tag], name).load_state_dict(ck["sac"][tag][name])
        sacs[tag].log_alpha.data.copy_(ck["sac"][tag]["log_alpha"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT + "/runs/abs1")
    ap.add_argument("--steps", type=int, default=1_500_000, help="environment steps (each gives both arms one)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--utd", type=float, default=0.25, help="gradient updates per arm and step")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=6000, help="steps collected before any update")
    ap.add_argument("--critic-warm", type=int, default=6000, help="critic-only updates before the actors move")
    ap.add_argument("--ep-per-req", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=60000)
    ap.add_argument("--save-every", type=int, default=20000)
    ap.add_argument("--recycle", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--noise", type=float, default=-1.9,
                    help="log std of the exploration noise (fixed): its stationary spread per action")
    ap.add_argument("--noise-tau", type=float, default=0.25,
                    help="for how many seconds the exploration noise keeps its direction (0 = white noise)")
    ap.add_argument("--actor", default="awr", choices=["awr", "dpg"], help="how the actor is updated")
    ap.add_argument("--beta", type=float, default=0.3, help="advantage scale of the actor weights (awr)")
    ap.add_argument("--nstep", type=int, default=5, help="returns of the critic span this many steps")
    ap.add_argument("--alpha", type=float, default=0.05, help="entropy weight (fixed)")
    ap.add_argument("--dev0", type=float, default=0.04,
                    help="how far the actor may sit from the hand-written controller at the start, "
                         "in actions (one unit is 15-30 cm)")
    ap.add_argument("--dev1", type=float, default=0.30, help="the same after the annealing")
    ap.add_argument("--bc-anneal", type=float, default=0.6, help="fraction of the run over which dev0 grows to dev1")
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--ema", type=float, default=1.0, help="how much of each action reaches the target per step")
    ap.add_argument("--slew", type=float, default=0.0, help="max target move per action in m (0 = off)")
    ap.add_argument("--eval-seeds", type=int, default=8, help="serves per mode in the evaluations during training")
    ap.add_argument("--init", default="", help="checkpoint whose networks start the run")
    ap.add_argument("--resume", default="")
    ap.add_argument("--worker-timeout", type=float, default=300.0)
    ap.add_argument("--max-hours", type=float, default=12.0)
    args = ap.parse_args()

    os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(args.out, exist_ok=True)
    limit_threads()
    faulthandler.dump_traceback_later(300, repeat=True)   # shows where the learner sits if it ever stalls
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = {"recycle": args.recycle, "ema": args.ema, "slew": args.slew, "noise_tau": args.noise_tau}

    ctx = mp.get_context("spawn")
    workers = [spawn(ctx, abs_worker_main, (wid, cfg, 1000 + wid)) for wid in range(args.workers)]
    ev = spawn(ctx, abs_eval_worker_main, (cfg, 777))
    print("WORKERS_READY", len(workers), flush=True)

    sacs = {tag: SACBC(KIN_DIM, lr=args.lr, n=args.nstep, actor=args.actor, beta=args.beta) for tag in TAGS}
    for sac in sacs.values():          # the actors move more slowly than the critics
        sac.actor_opt = torch.optim.Adam(sac.actor.parameters(), lr=args.actor_lr)
    bufs = {tag: ReplayBuffer(KIN_DIM) for tag in TAGS}
    st = {"step": 0, "ep_index": 0, "updates": 0, "next_eval": args.eval_every, "next_save": args.save_every}
    fracs = {tag: 0.0 for tag in TAGS}
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cpu")
        for tag in TAGS:
            sacs[tag].actor.load_state_dict(ck["nets"][tag])
        print("INIT from %s (%s)" % (args.init, ck.get("kind", "trained %s steps" % ck.get("step"))), flush=True)
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        load_ckpt(sacs, ck)
        st.update({k: ck[k] for k in ("step", "ep_index", "updates")})
        st["next_eval"] = (st["step"] // args.eval_every + 1) * args.eval_every
        st["next_save"] = st["step"] + args.save_every
        print("RESUMED from step", st["step"], flush=True)

    log_path = os.path.join(args.out, "log.jsonl")
    t0 = time.time()

    def log(rec):
        rec["wall_s"] = round(time.time() - t0, 1)
        rec["step"] = st["step"]
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("LOG " + json.dumps(rec), flush=True)

    def nets_sd():
        return {tag: actor_sd(sacs[tag]) for tag in TAGS}

    def save(tag):
        ck = {"nets": nets_sd(), "sac": {tag: sacs[tag].state() for tag in TAGS}, "step": st["step"],
              "updates": st["updates"], "args": vars(args)}
        tmp = os.path.join(args.out, "ckpt_%s.pt.tmp" % tag)
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(args.out, "ckpt_%s.pt" % tag))

    def dev_allow():
        f = min(max(st["step"] / max(args.bc_anneal * args.steps, 1.0), 0.0), 1.0)
        return args.dev0 * (args.dev1 / args.dev0) ** f

    def keep_fixed():
        with torch.no_grad():   # neither the noise nor its weight is learned
            for sac in sacs.values():
                sac.actor.log_std.fill_(args.noise)
                sac.log_alpha.fill_(math.log(args.alpha))

    keep_fixed()
    ev_req, ev_pending, ev_sd, ev_modes = 0, False, None, []
    modes = ["right", "left", "both"]

    def eval_send(sd, seeds, mode):
        nonlocal ev_req, ev_pending
        ev_req += 1
        if request(ctx, ev, ("eval", ev_req, sd, seeds, mode), abs_eval_worker_main, (cfg, 777)):
            ev_pending = True
            return True
        return False

    def eval_check(timeout):
        """Waits up to timeout s for the pending eval; returns the answer or None.
        A dead or silent eval worker is respawned and the rest of its round dropped."""
        nonlocal ev_pending, ev_modes
        if not ev_pending:
            return None
        msg = recv(ev, timeout)
        ev_pending = False
        if msg is None:
            log({"kind": "eval_lost", "req": ev_req})
            respawn(ctx, ev, abs_eval_worker_main, (cfg, 777))
            ev_modes = []
            return None
        if msg[0] == "evalres" and msg[1] == ev_req:
            return msg
        log({"kind": "eval_stale", "got": msg[1] if len(msg) > 1 else None, "wanted": ev_req})
        return None

    def eval_tick():
        nonlocal ev_pending, ev_sd, ev_modes
        if not ev_pending:
            if not ev_modes and st["step"] >= st["next_eval"]:
                ev_sd, ev_modes = nets_sd(), modes[:]
                st["next_eval"] += args.eval_every
                save("e%d" % st["step"])          # a snapshot per evaluation, to pick from later
            if ev_modes:
                eval_send(ev_sd, list(range(70000, 70000 + args.eval_seeds)), ev_modes.pop(0))
        if ev_pending and (ev["conn"].poll(0) or not ev["proc"].is_alive()):
            msg = eval_check(1.0)
            if msg is not None:
                summ = abs_summarize(msg[2])
                summ.update({"kind": "eval", "mode": msg[3]})
                log(summ)

    def dispatch():
        """Sends the next episode to every worker."""
        sd_now = nets_sd()
        for w in workers:
            seed0 = 30_000_000 + args.seed * 1_000_000 + st["ep_index"] * 1000
            st["ep_index"] += 1
            request(ctx, w, ("collect", st["ep_index"], sd_now, args.ep_per_req, seed0),
                    abs_worker_main, (w["wid"], cfg, 1000 + w["wid"]))

    def deviation():
        """Mean distance (cm) between each deterministic policy and the hand-written controller
        on 1024 states of its replay buffer."""
        out = {}
        for tag in TAGS:
            if bufs[tag].size < 64:
                continue
            idx = np.random.randint(0, bufs[tag].size, size=1024)
            o = bufs[tag].obs[idx]
            with torch.no_grad():
                mu, _ = sacs[tag].actor(torch.tensor(o))
            x1, y1 = fan_xy(torch.tanh(mu).numpy())
            x2, y2 = fan_xy(base_action(*puck_from_obs(o)))
            out[tag] = round(float(np.mean(np.hypot(x1 - x2, y1 - y2))) * 100.0, 2)
        return out

    last_log, recent, recycled = t0, [], 0
    q_l = p_l = q_a = q_s = q_w = 0.0
    dispatch()
    while st["step"] < args.steps:
        if (time.time() - t0) / 3600.0 > args.max_hours or os.path.exists(os.path.join(args.out, "STOP")):
            print("STOPPED by time limit or STOP file", flush=True)
            break
        n_new = 0
        for w in workers:
            msg = recv(w, args.worker_timeout)
            if msg is None or msg[0] != "episodes":
                log({"kind": "worker_lost", "wid": w["wid"], "msg": str(msg)[:200] if msg else "timeout"})
                respawn(ctx, w, abs_worker_main, (w["wid"], cfg, 1000 + w["wid"]))   # e.g. a stuck scene
                continue
            for tr_r, tr_l, info in msg[2]:
                if tr_r is not None and tr_l is not None:
                    bufs["right"].add_episode(tr_r)
                    bufs["left"].add_episode(tr_l)
                    n_new += len(tr_r["rew"])
                recent.append(info)
            if msg[3]:   # recycled or broken: it exits now, so replace it before the next dispatch
                recycled += 1
                w["proc"].join(10)
                respawn(ctx, w, abs_worker_main, (w["wid"], cfg, 1000 + w["wid"]))
        # the next episodes go out before the updates, so the workers collect while the learner trains
        if st["step"] + n_new < args.steps:
            dispatch()
        eval_tick()
        st["step"] += n_new
        keep_fixed()
        if st["step"] >= args.warmup and min(b.size for b in bufs.values()) >= args.batch:
            allow = dev_allow()
            for tag in TAGS:
                fracs[tag] += n_new * args.utd
                n_upd = int(fracs[tag])
                fracs[tag] -= n_upd
                for _ in range(n_upd):
                    idx, ret, nxt, fin = sample_nstep(bufs[tag], args.batch, args.nstep, sacs[tag].gamma)
                    o = bufs[tag].obs[idx]
                    batch = (o, bufs[tag].act[idx], ret, bufs[tag].obs[nxt], fin)
                    a_base = torch.tensor(base_action(*puck_from_obs(o)), dtype=torch.float32)
                    q_l, p_l, q_a, q_s, q_w = sacs[tag].update(batch, a_base, allow,
                                                                 update_actor=st["updates"] >= args.critic_warm)
                st["updates"] += n_upd
            keep_fixed()
        now = time.time()
        if now - last_log >= args.log_every:
            rec = abs_summarize(recent) if recent else {"episodes": 0, "errors": 0, "left_returns": 0.0,
                                                        "lost_right": 0, "lost_left": 0, "returns": 0.0}
            rec.update({"kind": "train", "sps": round(st["step"] / max(now - t0, 1e-6), 1),
                        "updates": st["updates"], "q_loss": round(q_l, 3), "pi_loss": round(p_l, 3),
                        "dev_allow": round(dev_allow(), 3), "bc_w": round(q_w, 3), "q_abs": round(q_a, 3),
                        "q_sens": round(q_s, 4),
                        "dev_cm": deviation(), "buffer": bufs["right"].size, "recycled": recycled})
            log(rec)
            recent, last_log = [], now
        if st["step"] >= st["next_save"]:
            save("latest")
            st["next_save"] += args.save_every
    save("latest")
    save("final")
    st["next_eval"] = 10 ** 18
    for _ in range(300):            # finish the evaluation round that may still be in flight
        eval_tick()
        if not ev_pending and not ev_modes:
            break
        time.sleep(1.0)
    with open(os.path.join(args.out, "final.json"), "w") as f:
        json.dump({"step": st["step"], "updates": st["updates"], "wall_s": round(time.time() - t0, 1),
                   "args": vars(args)}, f, indent=1)
    for w in workers:
        stop(w)
    stop(ev)
    faulthandler.cancel_dump_traceback_later()
    print("TRAIN_DONE", st["step"], flush=True)


if __name__ == "__main__":
    main()
