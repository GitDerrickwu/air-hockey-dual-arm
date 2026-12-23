"""SAC training of the right-arm MLP in the duel gym.

The learner process owns SAC and the replay buffer.  N worker processes each hold
a DuelGym and collect whole episodes on request (strict request-response over a
Pipe).  One eval worker scores the deterministic policy on fixed seeds.  A worker
that does not answer within --worker-timeout is killed and respawned: the
scripted opponent's motion planner hangs very rarely.  Workers are also recycled
after --recycle episodes (scene rebuilds leak a little memory), a failed episode
is retried instead of killing its worker, and every answer carries the id of the
request it answers, so a late answer is never taken for the next one.

Run:  python -u train_duel.py --out runs/res1 --steps 1000000
Create the file <out>/STOP to end a run cleanly.
"""
import argparse
import copy
import faulthandler
import json
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

ROOT = os.environ.get("AH_ROOT", "/data/home/ah")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ACT_DIM = 3


def limit_threads():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)


def make_actor(obs_dim, hidden=256):
    class Actor(nn.Module):
        def __init__(s):
            super().__init__()
            s.l1 = nn.Linear(obs_dim, hidden)
            s.l2 = nn.Linear(hidden, hidden)
            s.mu = nn.Linear(hidden, ACT_DIM)
            s.log_std = nn.Parameter(torch.zeros(ACT_DIM))
            nn.init.zeros_(s.mu.weight)   # zero residual at step 0: start from the analytic base
            nn.init.zeros_(s.mu.bias)

        def forward(s, o):
            h = torch.relu(s.l1(o))
            h = torch.relu(s.l2(h))
            return s.mu(h), torch.clamp(s.log_std, -5, 2)

        def sample(s, o):
            mu, ls = s.forward(o)
            std = ls.exp()
            z = mu + std * torch.randn_like(mu)
            a = torch.tanh(z)
            logp = (-0.5 * ((z - mu) / (std + 1e-6)) ** 2 - ls - float(np.log(2.0))).sum(1)
            logp = logp - torch.log(1 - a ** 2 + 1e-6).sum(1)
            return a, logp

    return Actor()


class ReplayBuffer:
    def __init__(self, obs_dim, capacity=1_000_000):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, ACT_DIM), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.obs2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr, self.size, self.cap = 0, 0, capacity

    def add_episode(self, tr):
        n = len(tr["rew"])
        if n == 0:
            return 0
        idx = (self.ptr + np.arange(n)) % self.cap
        self.obs[idx] = tr["obs"]
        self.act[idx] = tr["act"]
        self.rew[idx] = tr["rew"]
        self.obs2[idx] = tr["next"]
        self.done[idx] = tr["done"]
        self.ptr = int((self.ptr + n) % self.cap)
        self.size = int(min(self.size + n, self.cap))
        return n


class SAC:
    def __init__(self, obs_dim, hidden=256, lr=3e-4, gamma=0.99, tau=0.005,
                 init_alpha=0.2, target_entropy=-3.0, alpha_floor=0.02):
        self.gamma, self.tau, self.alpha_floor = gamma, tau, alpha_floor
        self.target_entropy = target_entropy
        self.actor = make_actor(obs_dim, hidden)

        class QNet(nn.Module):
            def __init__(s):
                super().__init__()
                s.net = nn.Sequential(nn.Linear(obs_dim + ACT_DIM, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

            def forward(s, o, a):
                return s.net(torch.cat([o, a], dim=1)).squeeze(-1)

        self.q1, self.q2 = QNet(), QNet()
        self.q1_target, self.q2_target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for p in list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad = False
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

    def alpha(self):
        return float(self.log_alpha.detach().exp())

    def update(self, batch):
        s, a, r, s2, d = [torch.tensor(x, dtype=torch.float32) for x in batch]
        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            target = r + self.gamma * (1 - d) * (torch.min(self.q1_target(s2, a2), self.q2_target(s2, a2))
                                                 - self.alpha() * logp2)
        q1v, q2v = self.q1(s, a), self.q2(s, a)
        q_loss = ((q1v - target) ** 2).mean() + ((q2v - target) ** 2).mean()
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()
        a_new, logp = self.actor.sample(s)
        pi_loss = (self.alpha() * logp - torch.min(self.q1(s, a_new), self.q2(s, a_new))).mean()
        self.actor_opt.zero_grad()
        pi_loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(min=float(np.log(self.alpha_floor)))
            for tp, p in zip(self.q1_target.parameters(), self.q1.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
            for tp, p in zip(self.q2_target.parameters(), self.q2.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return float(q_loss), float(pi_loss)

    def state(self):
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "q1_target": self.q1_target.state_dict(), "q2_target": self.q2_target.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "q_opt": self.q_opt.state_dict(),
                "log_alpha": self.log_alpha.detach().clone(), "alpha_opt": self.alpha_opt.state_dict()}


def err_info(exc):
    """Placeholder for an episode or match that could not be run at all."""
    return {"returns": 0, "right_returns": 0, "winner": None, "end": "error",
            "failure": "error: %s" % type(exc).__name__, "success": False, "actions": 0, "ticks": 0,
            "peak_right": 0.0, "return_vy": [], "error": str(exc)[:200]}


# ------------------------------------------------------------------ workers
def worker_main(conn, wid, cfg, seed):
    built = 0
    try:
        limit_threads()
        import torch
        from duel_gym import DuelGym
        env = DuelGym(seed=seed, obs_mode=cfg["obs_mode"], action_mode=cfg["action_mode"])
        net = make_actor(env.obs_dim)
        conn.send(("ready",))
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                conn.send(("closed",))
                return
            req_id, sd, n_ep, seed0 = msg[1:]
            net.load_state_dict(sd)

            def policy(o):
                with torch.no_grad():
                    mu, ls = net(torch.tensor(o, dtype=torch.float32).reshape(1, -1))
                    a = torch.tanh(mu + ls.exp() * torch.randn_like(mu))
                return a.squeeze(0).numpy()

            out = []
            for i in range(n_ep):
                last = None
                for attempt in range(3):
                    try:
                        env.reset(seed0 + i)
                        built += 1
                        tr, info = env.collect(policy, record=True)
                        out.append((tr, info))
                        last = None
                        break
                    except Exception as exc:  # retry the seed; a broken scene is left to the learner
                        last = exc
                        print("WORKER %d seed %d attempt %d failed: %r" % (wid, seed0 + i, attempt, exc),
                              file=sys.stderr, flush=True)
                if last is not None:
                    out.append((None, err_info(last)))
            conn.send(("episodes", req_id, out, built >= cfg["recycle"]))
            if built >= cfg["recycle"] or all(tr is None for tr, _ in out):
                return
    except EOFError:
        return


def eval_worker_main(conn, cfg, seed):
    built = 0
    try:
        limit_threads()
        import torch
        from duel_gym import DuelGym
        env = DuelGym(seed=seed, obs_mode=cfg["obs_mode"], action_mode=cfg["action_mode"])
        net = make_actor(env.obs_dim)
        conn.send(("ready",))
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                conn.send(("closed",))
                return
            req_id, sd, seeds, mode = msg[1:]
            if sd is not None:   # the base controller needs no network
                net.load_state_dict(sd)

            if mode == "base":
                def policy(o):
                    return np.zeros(ACT_DIM, dtype=np.float64)
            else:
                def policy(o):
                    with torch.no_grad():
                        mu, _ = net(torch.tensor(o, dtype=torch.float32).reshape(1, -1))
                    return torch.tanh(mu).squeeze(0).numpy()

            rows = []
            for s in seeds:
                try:
                    env.reset(s)
                    built += 1
                    _, info = env.collect(policy, record=False)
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


# ------------------------------------------------------------------- utils
def actor_sd(sac):
    return {k: v.detach().cpu().clone() for k, v in sac.actor.state_dict().items()}


def spawn(ctx, target, args, timeout=240):
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=target, args=(child,) + args, daemon=True)
    proc.start()
    child.close()
    if not parent.poll(timeout):
        proc.kill()
        raise RuntimeError("worker did not become ready in %ss" % timeout)
    msg = parent.recv()
    if msg[0] != "ready":
        proc.kill()
        raise RuntimeError("worker start failed: %r" % (msg[:1],))
    return {"conn": parent, "proc": proc, "wid": args[0] if isinstance(args[0], int) else -1}


def stop(w):
    try:
        w["conn"].send(("close",))
        if w["conn"].poll(5):
            w["conn"].recv()
    except Exception:
        pass
    if w["proc"].is_alive():
        w["proc"].terminate()
    w["proc"].join(5)
    if w["proc"].is_alive():
        w["proc"].kill()
        w["proc"].join(5)
    try:
        w["conn"].close()
    except Exception:
        pass


def recv(w, timeout):
    """Returns the worker's message, or None if it did not answer in time or its
    pipe closed (EOF, reset) before or instead of answering."""
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left > 0 and w["proc"].is_alive() and not w["conn"].poll(min(5.0, left)):
            continue
        if w["conn"].poll(0):
            try:
                return w["conn"].recv()
            except Exception:
                return None
        return None


def gone(w):
    """True once an idle worker has closed its end of the pipe.  Only call it with
    no request in flight: then anything readable is the end of the pipe, not an answer."""
    if not w["proc"].is_alive():
        return True
    if w["conn"].poll(0):
        try:
            w["conn"].recv()
        except Exception:
            pass
        return True
    return False


def respawn(ctx, w, target, args):
    stop(w)
    nw = spawn(ctx, target, args)
    w["conn"], w["proc"] = nw["conn"], nw["proc"]


def request(ctx, w, msg, target, args):
    """Sends a request to an idle worker, replacing the worker if it has already
    exited (recycled workers exit right after their last answer)."""
    for _ in range(3):
        try:
            if gone(w):
                respawn(ctx, w, target, args)
            w["conn"].send(msg)
            return True
        except Exception:
            respawn(ctx, w, target, args)
    return False


def summarize(infos):
    bad = [i for i in infos if i.get("error")]
    infos = [i for i in infos if not i.get("error")]
    ret = np.array([i["returns"] for i in infos], dtype=float)
    rr = np.array([i["right_returns"] for i in infos], dtype=float)
    ends = {}
    for i in infos:
        key = i["failure"] if i["failure"] else ("goal" if i["winner"] else i["end"])
        key = str(key).split(":")[0]
        ends[key] = ends.get(key, 0) + 1
    return {"episodes": len(infos), "returns": float(ret.mean()) if len(ret) else 0.0,
            "right_returns": float(rr.mean()) if len(rr) else 0.0,
            "success": int(sum(1 for i in infos if i["success"])),
            "goals_for": int(sum(1 for i in infos if i["winner"] == "right")),
            "goals_against": int(sum(1 for i in infos if i["winner"] == "left")),
            "ends": ends, "errors": len(bad)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT + "/runs/res1")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--utd", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--ep-per-req", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=25000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--replay-every", type=int, default=50000)
    ap.add_argument("--recycle", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--worker-timeout", type=float, default=300.0)
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--label", default="res")
    args = ap.parse_args()

    os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(args.out, exist_ok=True)
    limit_threads()
    faulthandler.dump_traceback_later(300, repeat=True)   # shows where the learner sits if it ever stalls
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = {"obs_mode": "with_ref", "action_mode": "residual", "recycle": args.recycle}
    obs_dim = 13

    ctx = mp.get_context("spawn")
    workers = []
    for wid in range(args.workers):
        workers.append(spawn(ctx, worker_main, (wid, cfg, 1000 + wid)))
    ev = spawn(ctx, eval_worker_main, (cfg, 777))
    print("WORKERS_READY", len(workers), flush=True)

    sac = SAC(obs_dim)
    buf = ReplayBuffer(obs_dim)
    st = {"step": 0, "ep_index": 0, "updates": 0, "frac": 0.0, "best": -1.0,
          "next_eval": args.eval_every, "next_save": args.save_every}
    best_sd = None
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        sac.actor.load_state_dict(ck["sac"]["actor"])
        sac.q1.load_state_dict(ck["sac"]["q1"])
        sac.q2.load_state_dict(ck["sac"]["q2"])
        sac.q1_target.load_state_dict(ck["sac"]["q1_target"])
        sac.q2_target.load_state_dict(ck["sac"]["q2_target"])
        sac.actor_opt.load_state_dict(ck["sac"]["actor_opt"])
        sac.q_opt.load_state_dict(ck["sac"]["q_opt"])
        sac.log_alpha.data.copy_(ck["sac"]["log_alpha"])
        sac.alpha_opt.load_state_dict(ck["sac"]["alpha_opt"])
        st.update({k: ck[k] for k in ("step", "ep_index", "updates", "frac", "best")})
        st["next_eval"] = (st["step"] // args.eval_every + 1) * args.eval_every
        st["next_save"] = st["step"] + args.save_every
        replay_path = os.path.join(os.path.dirname(args.resume), "replay.npz")
        if os.path.exists(replay_path):
            d = np.load(replay_path)
            for k in ("obs", "act", "rew", "obs2", "done"):
                getattr(buf, k)[:] = d[k]
            buf.ptr, buf.size = int(d["ptr"]), int(d["size"])
            if int(d["ptr"]) != st["step"] % buf.cap:
                print("replay.npz was saved at another step than the checkpoint (ptr %d, step %d): "
                      "it holds fewer transitions, which is harmless" % (int(d["ptr"]), st["step"]), flush=True)
        best_path = os.path.join(os.path.dirname(args.resume), "ckpt_best.pt")
        if os.path.exists(best_path):
            best_sd = torch.load(best_path, map_location="cpu")["sac"]["actor"]
        print("RESUMED from step", st["step"], "buffer", buf.size, flush=True)

    log_path = os.path.join(args.out, "log.jsonl")
    t0 = time.time()

    def log(rec):
        rec["wall_s"] = round(time.time() - t0, 1)
        rec["step"] = st["step"]
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("LOG " + json.dumps(rec), flush=True)

    def save(tag="latest", replay=False):
        ck = {"sac": sac.state(), "step": st["step"], "ep_index": st["ep_index"],
              "updates": st["updates"], "frac": st["frac"], "best": st["best"], "args": vars(args)}
        tmp = os.path.join(args.out, "ckpt_%s.pt.tmp" % tag)
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(args.out, "ckpt_%s.pt" % tag))
        if replay:
            np.savez(os.path.join(args.out, "replay.npz"), obs=buf.obs, act=buf.act, rew=buf.rew,
                     obs2=buf.obs2, done=buf.done, ptr=buf.ptr, size=buf.size)
            return st["step"]
        return None

    # ---- eval requests: one in flight at a time, each tagged with an id
    ev_req, ev_pending = 0, False

    def eval_send(sd, seeds, mode):
        nonlocal ev_req, ev_pending
        ev_req += 1
        if request(ctx, ev, ("eval", ev_req, sd, seeds, mode), eval_worker_main, (cfg, 777)):
            ev_pending = True
            return True
        return False

    def eval_check(timeout):
        """Waits up to timeout s for the pending eval; returns the answer or None.
        A dead or silent eval worker is respawned and its request dropped."""
        nonlocal ev_pending
        if not ev_pending:
            return None
        msg = recv(ev, timeout)
        ev_pending = False
        if msg is None:
            log({"kind": "eval_lost", "req": ev_req})
            respawn(ctx, ev, eval_worker_main, (cfg, 777))
            return None
        if msg[0] == "evalres" and msg[1] == ev_req:
            return msg
        log({"kind": "eval_stale", "got": msg[1] if len(msg) > 1 else None, "wanted": ev_req})
        return None

    def eval_run(sd, seeds, mode):
        """One complete evaluation; a lost eval worker costs a retry, not the run."""
        for _ in range(4):
            if eval_send(sd, seeds, mode):
                while ev_pending:
                    msg = eval_check(120.0)
                    if msg is not None:
                        return msg
        return None

    last_log = t0
    last_replay = -10 ** 9
    recent = []
    recycled = 0
    q_l = p_l = 0.0
    while st["step"] < args.steps:
        if (time.time() - t0) / 3600.0 > args.max_hours or os.path.exists(os.path.join(args.out, "STOP")):
            print("STOPPED by time limit or STOP file", flush=True)
            break
        # dispatch collection and (when due) an evaluation
        sd_now = actor_sd(sac)
        for w in workers:
            seed0 = 10_000_000 + args.seed * 1_000_000 + st["ep_index"] * 1000
            st["ep_index"] += 1
            request(ctx, w, ("collect", st["ep_index"], sd_now, args.ep_per_req, seed0),
                    worker_main, (w["wid"], cfg, 1000 + w["wid"]))
        if not ev_pending and st["step"] >= st["next_eval"]:
            if eval_send(sd_now, list(range(70000, 70012)), "policy"):
                st["next_eval"] += args.eval_every
        if ev_pending and (ev["conn"].poll(0) or not ev["proc"].is_alive()):
            msg = eval_check(1.0)
            if msg is not None:
                summ = summarize(msg[2])
                summ.update({"kind": "eval", "mode": msg[3]})
                log(summ)
                if summ["returns"] > st["best"]:
                    st["best"] = summ["returns"]
                    best_sd = actor_sd(sac)
                    save("best")
        # gather episodes
        n_new = 0
        for w in workers:
            msg = recv(w, args.worker_timeout)
            if msg is None or msg[0] != "episodes":
                log({"kind": "worker_lost", "wid": w["wid"],
                     "msg": str(msg)[:200] if msg else "timeout"})
                respawn(ctx, w, worker_main, (w["wid"], cfg, 1000 + w["wid"]))   # e.g. stuck in the planner
                continue
            for tr, info in msg[2]:
                if tr is not None:
                    n_new += buf.add_episode(tr)
                recent.append(info)
            if msg[3]:   # recycled or broken: it exits now and is replaced at the next dispatch
                recycled += 1
        st["step"] += n_new
        # updates
        if st["step"] >= args.warmup and buf.size >= args.batch:
            st["frac"] += n_new * args.utd
            n_upd = int(st["frac"])
            st["frac"] -= n_upd
            for _ in range(n_upd):
                q_l, p_l = sac.update(buf_sample(buf, args.batch))
            st["updates"] += n_upd
        # periodic logging and checkpointing
        now = time.time()
        if now - last_log >= 60.0:
            rec = summarize(recent) if recent else {"episodes": 0, "errors": 0}
            rec.update({"kind": "train", "sps": round(st["step"] / max(now - t0, 1e-6), 1),
                        "updates": st["updates"], "q_loss": round(q_l, 3), "pi_loss": round(p_l, 3),
                        "alpha": round(sac.alpha(), 4), "buffer": buf.size, "recycled": recycled})
            log(rec)
            recent = []
            last_log = now
        if st["step"] >= st["next_save"]:
            last_replay = save("latest", replay=st["step"] - last_replay >= args.replay_every) or last_replay
            st["next_save"] += args.save_every
    save("latest", replay=st["step"] - last_replay >= 5000)
    # ---- final evaluation on unseen seeds: latest policy, best policy, analytic base
    if ev_pending:
        msg = eval_check(180.0)
        if msg is not None:
            summ = summarize(msg[2])
            summ.update({"kind": "eval", "mode": msg[3]})
            log(summ)
    final, seeds = {}, list(range(71000, 71030))
    for name, sd, mode in (("policy", actor_sd(sac), "policy"), ("best", best_sd, "policy"), ("base", None, "base")):
        if sd is None and mode == "policy":
            continue
        msg = eval_run(sd, seeds, mode)
        if msg is None:
            final[name] = {"kind": "final_eval", "name": name, "mode": mode, "error": "eval worker failed 3 times"}
        else:
            final[name] = dict(summarize(msg[2]), kind="final_eval", name=name, mode=mode, seeds="71000-71029")
        log(final[name])
    with open(os.path.join(args.out, "final.json"), "w") as f:
        json.dump({"final": final, "step": st["step"], "updates": st["updates"],
                   "wall_s": round(time.time() - t0, 1)}, f, indent=1)
    for w in workers:
        stop(w)
    stop(ev)
    faulthandler.cancel_dump_traceback_later()
    print("TRAIN_DONE", st["step"], flush=True)


def buf_sample(buf, batch):
    idx = np.random.randint(0, buf.size, size=batch)
    return buf.obs[idx], buf.act[idx], buf.rew[idx], buf.obs2[idx], buf.done[idx]


if __name__ == "__main__":
    main()
