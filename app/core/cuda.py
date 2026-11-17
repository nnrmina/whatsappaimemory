"""Preload pip-provided CUDA 12 runtime libraries (cuBLAS, cuDNN) for CTranslate2.

The system has no CUDA toolkit; the `nvidia-*-cu12` wheels ship the needed libs.
Must run before the first GPU inference.
"""
import ctypes
import glob
import importlib.util
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
_done = False


def preload_cuda_libs() -> None:
    global _done
    if _done:
        return
    _done = True
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(pkg)
        if not spec or not spec.submodule_search_locations:
            continue
        libdir = Path(next(iter(spec.submodule_search_locations))) / "lib"
        # cudnn splits into sub-libs; load all, ignore ones with unmet deps (loaded lazily).
        for so in sorted(glob.glob(str(libdir / "lib*.so*"))):
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                logger.debug("CUDA lib not preloaded: %s", Path(so).name)
