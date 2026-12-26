"""ctypes wrapper around `encoder/fast_cdf.c` (auto-compiles into `encoder/.cache/libfast_cdf.so`)."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "fast_cdf.c"
_CACHE_DIR = _HERE / ".cache"
_SO = _CACHE_DIR / "libfast_cdf.so"
_LIB: ctypes.CDLL | None = None


def load_fast_cdf() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not _SO.exists() or _SO.stat().st_mtime < _SRC.stat().st_mtime:
        subprocess.run(
            ["cc", "-O3", "-std=c11", "-shared", "-fPIC", str(_SRC), "-o", str(_SO)],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO))
    lib.pl_pack_chapter.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.pl_pack_chapter.restype = ctypes.c_int
    lib.pl_pack_free.argtypes = [ctypes.c_void_p]
    lib.pl_pack_free.restype = None
    _LIB = lib
    return lib


def pack_chapter_fast(
    tokens: np.ndarray,
    gpu_lo: np.ndarray,
    gpu_hi: np.ndarray,
    vocab_size: int,
    max_order: int,
    skip_entropy_q16: int,
) -> tuple[bytes, int]:
    """Encode one chapter via C11 `pl_pack_chapter` (releases GIL during call)."""
    lib = load_fast_cdf()
    t_arr = np.ascontiguousarray(tokens, dtype=np.int32)
    lo_arr = np.ascontiguousarray(gpu_lo, dtype=np.uint32)
    hi_arr = np.ascontiguousarray(gpu_hi, dtype=np.uint32)
    n = len(t_arr)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    out_skip = ctypes.c_size_t(0)
    rc = lib.pl_pack_chapter(
        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n,
        lo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        vocab_size,
        max_order,
        skip_entropy_q16,
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
        ctypes.byref(out_skip),
    )
    if rc != 0:
        raise RuntimeError(f"pl_pack_chapter failed ({rc})")
    try:
        payload = ctypes.string_at(out_ptr, out_len.value)
    finally:
        lib.pl_pack_free(out_ptr)
    return payload, int(out_skip.value)
