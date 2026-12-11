"""nrt_prof.py (ported from Hy4 hy4gk_dfly/nrt_prof.py): an in-process Neuron device profile of a chosen GK step
costs device memory from the first program on and ran the GK decode out of HBM at load).

The runtime calls `window(step, active)` once a step on every rank (ranks step in lockstep, so all of them open and
close the window at the same step). With DSV41_PROF_DIR set, the first step with step >= DSV41_PROF_MIN_STEP (200) and
active >= DSV41_PROF_MIN_ACTIVE (1) opens an inspect session through libnrt's C API (nrt_inspect_begin_with_options:
device profile only, model mode = the first execution of each NEFF on this core after the begin, i.e. this step's
programs); DSV41_PROF_STEPS (4) steps later the session is stopped and written to DSV41_PROF_DIR/rank<r>/ (ntff + neff).
DSV41_PROF_RANKS (0): the ranks that profile. One window a process. DSV41_PROF_MODE=session profiles everything on the core inside the window instead (needs free
HBM for the notification buffers: begin fails with NRT_RESOURCE (4) on a full core; the window is then skipped).
Failures only log: serving never stops for the profiler."""
from __future__ import annotations

import ctypes
import logging
import os

logger = logging.getLogger(__name__)

DIR = os.environ.get("DSV41_PROF_DIR", "")
MIN_STEP = int(os.environ.get("DSV41_PROF_MIN_STEP", "200"))
MIN_ACTIVE = int(os.environ.get("DSV41_PROF_MIN_ACTIVE", "1"))
STEPS = int(os.environ.get("DSV41_PROF_STEPS", "4"))
MODE = {"model": 1, "session": 2}[os.environ.get("DSV41_PROF_MODE", "model")]
# the ranks that profile (the others run unprofiled: a one-rank session still records that rank's collective waits)
RANKS = {int(r) for r in os.environ.get("DSV41_PROF_RANKS", "0").split(",") if r.strip()}

_state = {"open_at": None, "done": False}


def _lib():
    path = "libnrt.so.1"
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                if "libnrt.so" in line:
                    path = line.split()[-1]
                    break
    except OSError:
        pass
    return ctypes.CDLL(path)


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"nrt_prof: {what} returned NRT status {rc}")


def begin(out_dir: str) -> None:
    try:  # hand the torch-neuronx allocator's cached free blocks back: the profiler's notification buffers need HBM
        import torch
        torch.neuron.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    lib = _lib()
    opt = ctypes.c_void_p()
    _check(lib.nrt_inspect_config_allocate(ctypes.byref(opt)), "nrt_inspect_config_allocate")
    _check(lib.nrt_inspect_config_set_defaults(opt), "set_defaults")
    _check(lib.nrt_inspect_config_set_output_dir(opt, out_dir.encode()), "set_output_dir")
    for act, on in (("all", False), ("device_profile", True)):
        _check(lib.nrt_inspect_config_set_activity(opt, act.encode(), ctypes.c_bool(on)), f"set_activity {act}")
    _check(lib.nrt_inspect_config_set_enable_inspect(opt, ctypes.c_bool(True)), "set_enable_inspect")
    _check(lib.nrt_inspect_config_set_inspect_device_profile_mode(opt, ctypes.c_int(MODE)), "set_device_profile_mode")
    _check(lib.nrt_inspect_begin_with_options(opt), "nrt_inspect_begin_with_options")
    lib.nrt_inspect_config_free(opt)


def stop() -> None:
    _check(_lib().nrt_inspect_stop(), "nrt_inspect_stop")


def window(step: int, active: int, rank: int) -> None:
    """Open / close this process's one profile window (see the module doc). Cheap no-op when DSV41_PROF_DIR is unset."""
    if not DIR or _state["done"] or rank not in RANKS:
        return
    if _state["open_at"] is None:
        if step >= MIN_STEP and active >= MIN_ACTIVE:
            out = os.path.join(DIR, f"rank{rank:02d}")
            os.makedirs(out, exist_ok=True)
            try:
                begin(out)
            except RuntimeError as e:  # e.g. NRT_RESOURCE (4): no device memory for the profile buffers; serve on
                _state["done"] = True
                logger.warning("nrt_prof: rank %d: %s; no profile", rank, e)
                return
            _state["open_at"] = step
            logger.warning("nrt_prof: rank %d: device profile window opened at step %d (%d active) -> %s", rank, step, active, DIR)
    elif step >= _state["open_at"] + STEPS:
        _state["done"] = True
        try:
            stop()
        except RuntimeError as e:
            logger.warning("nrt_prof: rank %d: %s", rank, e)
        logger.warning("nrt_prof: rank %d: device profile window closed at step %d", rank, step)
