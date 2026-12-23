import inspect

import sapien
import sapien.physx as px

print("sapien", sapien.__version__)
words = ("gpu", "cuda", "device", "system", "config", "ccl")
sym = [n for n in dir(px) if not n.startswith("_")]
print("physx hits:", [n for n in sym if any(w in n.lower() for w in words)])
try:
    print("PhysxSystem sig:", inspect.signature(px.PhysxSystem.__init__))
except Exception as exc:
    print("PhysxSystem?", exc)
print("SceneConfig:", [f for f in dir(px.SceneConfig) if not f.startswith("_")])
