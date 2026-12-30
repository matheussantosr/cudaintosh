"""macOS thermal pressure, read so that it is current in every process.

A fanless Mac (MacBook Air) slows its GPU down under sustained load, which can change the time per step by several
times within one run. Benchmarks record this so a slow run can be told apart from a slow kernel.

The level comes from the system notification "com.apple.system.thermalpressurelevel" (libnotify, the source behind
OSThermalNotification), read with notify_get_state on every call: 0 nominal, 1 moderate, 2 heavy, 3 trapping,
4 sleeping. It is the same value in every process at the same moment.

Why not NSProcessInfo.thermalState, which earlier versions used: in a process that never runs a Cocoa run loop
(any plain Python script) it is read once and then never updated. A benchmark parent that ran for minutes kept
reporting "nominal" while a freshly started child process, and the system, already said otherwise; that is why
children sometimes recorded "fair" from their first step right after the parent printed "nominal". Measured on an
M2 Air under load: the long-lived process read nominal for 5 minutes while new processes read fair and the
notification said moderate, then heavy. NSProcessInfo's "fair" roughly corresponds to "moderate" here.
"""

from __future__ import annotations

import ctypes
import ctypes.util

STATES = ["nominal", "moderate", "heavy", "trapping", "sleeping"]
NOTIFY_NAME = b"com.apple.system.thermalpressurelevel"

_libc = None
_token = None


def _init() -> None:
    global _libc, _token
    libc = ctypes.CDLL(ctypes.util.find_library("System") or "/usr/lib/libSystem.dylib")
    token = ctypes.c_int()
    if libc.notify_register_check(NOTIFY_NAME, ctypes.byref(token)) != 0:
        raise OSError("notify_register_check failed")
    _libc, _token = libc, token


def thermal_state() -> int:
    """0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping; -1 if it cannot be read."""
    try:
        if _token is None:
            _init()
        state = ctypes.c_uint64()
        if _libc.notify_get_state(_token, ctypes.byref(state)) != 0:
            return -1
        return int(state.value)
    except Exception:
        return -1


def thermal_name(state: int | None = None) -> str:
    state = thermal_state() if state is None else state
    return STATES[state] if 0 <= state < len(STATES) else "unknown"


if __name__ == "__main__":
    print(thermal_name())
