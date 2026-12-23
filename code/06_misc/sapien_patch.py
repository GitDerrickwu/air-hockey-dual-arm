"""One-renderer-per-process patch for SAPIEN 3.

Every setup_demo() call creates a new sapien.SapienRenderer (a fresh Vulkan
instance). After ~9 creations in one process, Vulkan device enumeration fails:
RuntimeError: Failed to find a supported physical device "cuda:0".
SAPIEN 3 needs only ONE renderer per process (creating it explicitly is
deprecated). Import this module BEFORE building any env; sapien.SapienRenderer
then returns a shared instance.
"""
import sapien

_orig_renderer = sapien.SapienRenderer
_SHARED = None


class _SharedRenderer:
    def __new__(cls):
        global _SHARED
        if _SHARED is None:
            _SHARED = _orig_renderer()
        return _SHARED


sapien.SapienRenderer = _SharedRenderer
