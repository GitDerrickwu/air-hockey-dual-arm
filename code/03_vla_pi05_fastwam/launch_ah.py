#!/usr/bin/env python3
"""bwrap launcher for the pi0.5 rollout.

Identical isolation contract to launch_fw.py (verified GPU uuid, ro-bind root,
own pid/ipc namespaces, only GPU 3 or 4 exposed) **except** that the network
namespace is shared: the rollout has to reach the pi0.5 policy server on
127.0.0.1. Nothing else changes, so the sandbox still cannot see the other GPUs.

usage: python launch_ah.py <3|4> <workdir> <script.py> [args...]
env:   AH_EXTRA (comma separated KEY=VAL)
       AH_PY    python interpreter (default: the robotwin env)
       AH_RW    comma separated extra directories to bind read-write
"""
import os
import subprocess
import sys

GPU = {
    0: dict(uuid="GPU-f68fe884-5022-b2b0-cf92-11c4681f6699", card="card1", render="renderD128"),
    3: dict(uuid="GPU-acf0762d-6018-c8df-2932-1dda57dc1f6d", card="card4", render="renderD131"),
    4: dict(uuid="GPU-10644e45-e09a-b9b1-1409-233026752659", card="card5", render="renderD132"),
    # added: 0 is owned by training, 3/4 by a long-running vLLM service, so
    # evaluation rolls on 2 (sim) and 5 (policy server).
    2: dict(uuid="GPU-38815ac3-de19-89b6-c020-45acba3b17b0", card="card3", render="renderD130"),
    5: dict(uuid="GPU-bc76c78a-15c8-564e-4f7e-5117b5004d2c", card="card6", render="renderD133"),
}
PKG = os.environ.get("AH_PKG", "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg")
PY = os.environ.get("AH_PY", "/data/<USER>/robotwin_env/envs/robotwin/bin/python")
ICD = "/usr/share/vulkan/icd.d/nvidia_icd.json"

gpu = int(sys.argv[1])
workdir = sys.argv[2]
script = sys.argv[3]
rest = sys.argv[4:]
g = GPU[gpu]

pv = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                    capture_output=True, text=True)
have = pv.stdout.strip()
if have != g["uuid"]:
    print("GPU %d uuid mismatch: want %s got %r -- refusing" % (gpu, g["uuid"], have))
    sys.exit(2)

for d in ("/dev/shm/fw", "/dev/shm/cache", "/dev/shm/mpl"):
    subprocess.run(["mkdir", "-p", d], check=False)

argv = ["bwrap", "--die-with-parent", "--unshare-pid", "--unshare-ipc",
        "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--bind", "/dev/shm", "/dev/shm", "--dir", "/dev/dri",
        "--dev-bind", "/dev/dri/" + g["render"], "/dev/dri/" + g["render"],
        "--dev-bind", "/dev/dri/" + g["card"], "/dev/dri/" + g["card"],
        "--dev-bind", "/dev/nvidia%d" % gpu, "/dev/nvidia%d" % gpu,
        "--dev-bind", "/dev/nvidiactl", "/dev/nvidiactl",
        "--dev-bind", "/dev/nvidia-uvm", "/dev/nvidia-uvm",
        "--dev-bind", "/dev/nvidia-uvm-tools", "/dev/nvidia-uvm-tools",
        "--dev-bind", "/dev/nvidia-modeset", "/dev/nvidia-modeset",
        "--bind", PKG, PKG,
        "--unsetenv", "DISPLAY", "--unsetenv", "WAYLAND_DISPLAY",
        "--unsetenv", "XAUTHORITY", "--unsetenv", "XDG_RUNTIME_DIR",
        "--setenv", "CUDA_VISIBLE_DEVICES", g["uuid"],
        "--setenv", "VK_ICD_FILENAMES", ICD, "--setenv", "VK_DRIVER_FILES", ICD,
        "--setenv", "XDG_CACHE_HOME", "/dev/shm/cache",
        "--setenv", "MPLCONFIGDIR", "/dev/shm/mpl",
        "--setenv", "OMP_NUM_THREADS", "4",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
for kv in filter(None, os.environ.get("AH_EXTRA", "").split(",")):
    k, v = kv.split("=", 1)
    argv += ["--setenv", k, v]
for d in filter(None, os.environ.get("AH_RW", "").split(",")):
    subprocess.run(["mkdir", "-p", d], check=False)
    argv += ["--bind", d, d]
argv += ["--chdir", workdir, "--", PY, "-u", script] + rest

sys.exit(subprocess.call(argv))
