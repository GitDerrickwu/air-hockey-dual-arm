#!/usr/bin/env python3
"""Minimal length-prefixed pickle server for a trained openpi policy.

Runs in the openpi env (JAX). The rollout runs in the robotwin env (sapien) and
talks to this process over loopback, so the two incompatible dependency trees
never have to share an interpreter.
"""
import argparse
import pickle
import socket
import struct
import time

import numpy as np


def recvall(conn, n):
    buf = bytearray()
    while len(buf) < n:
        c = conn.recv(min(n - len(buf), 1 << 20))
        if not c:
            return None
        buf.extend(c)
    return bytes(buf)


def recv_obj(conn):
    hdr = recvall(conn, 8)
    if hdr is None:
        return None
    (n,) = struct.unpack(">Q", hdr)
    payload = recvall(conn, n)
    if payload is None:
        return None
    return pickle.loads(payload)


def send_obj(conn, obj):
    p = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack(">Q", len(p)) + p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_airhockey_lora")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--max-calls", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(args.config)
    policy = policy_config.create_trained_policy(cfg, args.dir)
    print("policy loaded in %.1fs (config=%s dir=%s)" % (time.time() - t0, args.config, args.dir), flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print("LISTENING %s:%d" % (args.host, args.port), flush=True)

    total = 0
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("client %s" % (addr,), flush=True)
        n = 0
        while True:
            obs = recv_obj(conn)
            if obs is None:
                break
            t = time.time()
            out = policy.infer(obs)
            dt = time.time() - t
            n += 1
            total += 1
            if n <= 3 or n % 20 == 0:
                print("call %d: infer %.3fs actions %s" % (n, dt, np.asarray(out["actions"]).shape), flush=True)
            send_obj(conn, {"actions": np.asarray(out["actions"]), "infer_s": dt})
            if args.max_calls and total >= args.max_calls:
                print("reached max_calls", flush=True)
                conn.close()
                return
        conn.close()
        print("client gone after %d calls" % n, flush=True)


if __name__ == "__main__":
    main()
