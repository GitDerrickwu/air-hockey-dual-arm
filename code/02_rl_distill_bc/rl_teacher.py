"""Improve the hand-written controller with reinforcement learning.

The controller is turned into a parametric policy (lever_policy.py): its meeting depth, its
aim point and the speed it aims the return at are a small function of the puck state.  What
is learned is therefore the policy's weights, and the return of an episode is exactly what
the user cares about: how many times the puck went back and forth before the rally ended.

Search is an evolution strategy with a common random seed set: every generation samples a
population of perturbations around the current weights, plays the same rallies with every one
of them (both arms use the same policy, mirrored, as in the `both` evaluation mode), and moves
the mean towards the elite.  Using the same rallies for the whole population removes most of
the luck of a single seed set from the comparison, which is what makes a few thousand
episodes enough at this dimensionality.

  python rl_teacher.py --out rl_teacher.npz --iters 60 --pop 24 --procs 32

Writes the weight history, the per-generation scores and a levers report next to --out.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

# A rollout uses no BLAS; without this every worker opens one thread per core and the
# 48 workers spend their time in the scheduler instead of in the physics.
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lever_policy_lin as lp  # noqa: E402

ENV = None
TAGS = ("right", "left")
FAST = False


def _init_worker(env_kwargs, fast):
    global ENV, TAGS, FAST
    from duel_gym_sp import DuelGymSP, TAGS as _T
    TAGS = _T
    FAST = bool(fast)
    ENV = DuelGymSP(**env_kwargs)
    if FAST:
        ENV.reset(0)


def _run_task(task):
    """One rally: returns (candidate index, seed, returns-or-None, error string)."""
    ci, theta, seed = task
    pol = lp.make_policy(theta)
    try:
        with contextlib.redirect_stdout(io.StringIO()):   # the sim prints every hit
            if FAST:
                ENV.reset_fast(int(seed))
            else:
                ENV.reset(int(seed))
            _, _, info = ENV.collect(pol, record=False)
        if info.get("end") in ("episode_cap",):
            return ci, seed, None, "episode_cap"
        return ci, seed, float(info["returns"]), ""
    except Exception as exc:            # a few seeds are physically unstable, not a verdict
        return ci, seed, None, str(exc)[:80]


def evaluate(pool, thetas, seeds):
    """(n_cand, n_seeds) matrix of rally lengths; NaN where the seed failed."""
    seeds = list(seeds)
    tasks = [(i, thetas[i], int(s)) for i in range(len(thetas)) for s in seeds]
    acc = np.full((len(thetas), len(seeds)), np.nan)
    si = {int(s): j for j, s in enumerate(seeds)}
    fails = []
    for ci, seed, r, err in pool.imap_unordered(_run_task, tasks, chunksize=1):
        if r is None:
            fails.append((seed, err))
        else:
            acc[ci, si[int(seed)]] = r
    return acc, fails


def block_sigma(n_param, s):
    return lp.block_sigma(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--train-seeds", type=int, default=24)
    ap.add_argument("--val-seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=77000)
    ap.add_argument("--seed-stride", type=int, default=0,
                    help="shift the training seed block by this much every generation; 0 keeps "
                         "one fixed block (lower variance, but the search can memorise it)")
    ap.add_argument("--val-seed0", type=int, default=78000)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--fast", action="store_true",
                    help="reuse the scene across rallies (skips setup_demo); the reset leaves a "
                         "bias behind (3.1 vs 5.7 rallies per rally), so it is off by default")
    ap.add_argument("--sigma", type=float, default=0.20)
    ap.add_argument("--sigma-decay", type=float, default=1.0)
    ap.add_argument("--sigma-min", type=float, default=0.4)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--rollback", type=float, default=0.35)
    ap.add_argument("--w-scale", type=float, default=1.0)
    ap.add_argument("--init", default="")
    ap.add_argument("--hit-y0", type=float, default=lp.HIT_Y0)
    ap.add_argument("--aim-x0", type=float, default=lp.AIM_X0)
    ap.add_argument("--ret0", type=float, default=lp.RET0)
    ap.add_argument("--max-returns", type=int, default=25)
    ap.add_argument("--max-actions", type=int, default=4000)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    theta = (np.load(args.init)["theta"] if args.init else
             lp.init_theta(args.hit_y0, args.aim_x0, args.ret0, seed=args.seed, w_scale=args.w_scale))
    train_seeds = list(range(args.seed0, args.seed0 + args.train_seeds))
    val_seeds = list(range(args.val_seed0, args.val_seed0 + args.val_seeds))

    env_kwargs = dict(seed=0, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0,
                      max_returns=args.max_returns, max_actions_total=args.max_actions)
    hist = {"args": vars(args), "gens": []}
    t0 = time.time()

    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(args.procs, initializer=_init_worker, initargs=(env_kwargs, args.fast)) as pool:
        # generation 0: the starting teacher, on both seed sets
        acc, fails = evaluate(pool, [theta], train_seeds)
        base_train = float(np.nanmean(acc))
        accv, failsv = evaluate(pool, [theta], val_seeds)
        base_val = float(np.nanmean(accv))
        print("start teacher  train %.3f (%d rallies)  held-out %.3f  fails %d/%d  (%.0f s)" % (
            base_train, int(np.sum(~np.isnan(acc))), base_val, len(fails), len(fails) + int(np.sum(~np.isnan(acc))),
            time.time() - t0), flush=True)
        hist["start"] = {"train": base_train, "val": base_val}

        mu = theta.copy()
        sig = block_sigma(lp.N_PARAM, args.sigma)
        best = {"val": base_val, "theta": theta.copy(), "gen": 0}
        for gen in range(1, args.iters + 1):
            Z = rng.standard_normal((args.pop, lp.N_PARAM))
            cands = np.concatenate([mu[None, :], mu[None, :] + Z * sig[None, :]], axis=0)
            cands = lp.project(cands)
            gseeds = [args.seed0 + gen * args.seed_stride + i for i in range(args.train_seeds)]
            acc, fails = evaluate(pool, list(cands), gseeds)
            score = np.nanmean(acc, axis=1)
            score[np.isnan(score)] = -1.0
            order = np.argsort(-score)
            # One-sided update against mu: only candidates that beat mu push the mean, so a
            # generation where every perturbation is worse leaves the teacher where it is
            # instead of walking into a worse region on noise.
            adv = score[1:] - score[0]
            sd = float(np.std(adv)) + 1e-6
            w = np.clip(adv / sd, 0.0, 1.0)
            if w.sum() > 0:
                mu = lp.project(mu + args.alpha * ((w @ Z) / (w.sum() * sig)))
            sig = np.maximum(sig * args.sigma_decay, block_sigma(lp.N_PARAM, args.sigma) * args.sigma_min)
            row = {"gen": gen, "pop_mean": float(score.mean()), "pop_max": float(score.max()),
                   "mu": float(score[0]), "best": float(score[order[0]]),
                   "adv_mean": float(adv.mean()), "adv_se": float(sd / np.sqrt(len(adv))),
                   "sigma": float(sig.mean()), "secs": float(time.time() - t0),
                   "fails": len(fails)}
            hist["gens"].append(row)
            print("gen %3d  pop mean %.3f max %.3f  mu %.3f  best %.3f  adv %+.2f+-%.2f  sigma %.3f  %5.0f s  fails %d" % (
                gen, row["pop_mean"], row["pop_max"], row["mu"], row["best"],
                row["adv_mean"], row["adv_se"], row["sigma"], row["secs"], len(fails)), flush=True)
            if gen % args.check_every == 0 or gen == args.iters:
                accv, _ = evaluate(pool, [mu], val_seeds)
                v = float(np.nanmean(accv))
                row["val"] = v
                print("   held-out %.3f  (%s)" % (v, "best" if v > best["val"] else "keep"), flush=True)
                if v > best["val"]:
                    best = {"val": v, "theta": mu.copy(), "gen": gen}
                elif v < best["val"] - args.rollback and best["gen"] > 0:
                    mu = best["theta"].copy()
                    sig = np.maximum(sig * 0.6, block_sigma(lp.N_PARAM, args.sigma) * args.sigma_min)
                    print("   rollback to gen %d, sigma %.3f" % (best["gen"], sig[len(sig) - 1]), flush=True)
            np.savez(args.out, theta=mu, best=best["theta"], best_val=best["val"],
                     best_gen=best["gen"], history=json.dumps(hist))

    report = lp.lever_report(best["theta"]) if best["gen"] else None
    with open(args.out.replace(".npz", "_report.json"), "w") as f:
        json.dump({"start_train": base_train, "start_val": base_val, "best_val": best["val"],
                   "best_gen": best["gen"], "levers": report, "history": hist}, f, indent=1)
    np.savez(args.out, theta=mu, best=best["theta"], best_val=best["val"], best_gen=best["gen"],
             history=json.dumps(hist))
    print("RL_DONE %s  best held-out %.3f at gen %d  (from %.3f)  %.0f s" % (
        args.out, best["val"], best["gen"], base_val, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
