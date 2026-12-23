import inspect

import sapien.physx as px

for name in ("enable_gpu", "is_gpu_enabled", "set_gpu_memory_config", "PhysxGpuSystem",
             "PhysxCpuSystem"):
    fn = getattr(px, name, None)
    try:
        print(name, "->", inspect.signature(fn))
    except Exception:
        print(name, "->", type(fn))
    doc = inspect.getdoc(fn) or ""
    print("   doc:", " ".join(doc.split())[:300])
print("gpu enabled now:", px.is_gpu_enabled())
