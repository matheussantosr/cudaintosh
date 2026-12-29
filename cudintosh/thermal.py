"""macOS thermal state (NSProcessInfo.thermalState), read through the Objective-C runtime with ctypes.

A fanless Mac (MacBook Air) slows its GPU down under sustained load, which can change the time per step by several
times within one run. Benchmarks record this so a slow run can be told apart from a slow kernel.
"""

from __future__ import annotations

import ctypes
import ctypes.util

STATES = ["nominal", "fair", "serious", "critical"]

_get = None


def _init():
    global _get
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    send_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    send_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    info = send_ptr(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    sel = objc.sel_registerName(b"thermalState")
    _get = lambda: int(send_long(info, sel))  # noqa: E731


def thermal_state() -> int:
    """0 nominal, 1 fair, 2 serious, 3 critical; -1 if it cannot be read."""
    try:
        if _get is None:
            _init()
        return _get()
    except Exception:
        return -1


def thermal_name(state: int | None = None) -> str:
    state = thermal_state() if state is None else state
    return STATES[state] if 0 <= state < len(STATES) else "unknown"


if __name__ == "__main__":
    print(thermal_name())
