"""Fail-closed checks, compute record and resource waiting for the Lee2019 validation workflow.

The original study ran under two protocol locks (configs/R40_PROTOCOL.json, section "chronology"). A reader cannot
re-enact the original locks, so the workflow enforces the same ORDER locally instead:

  * every stage requires the distributed, integrity-checked protocol (experiments.runtime.load_protocol);
  * confirmation fits, the all-participant archive check and the final analysis require the local second lock
    (<workspace>/results/R40_LOCK2_LOCAL.json), which `select` writes from the development fits only;
  * confirmation network fits are limited to the standard recipe and the locally locked candidate.

The compute record (workspace data/r40/compute_ledger.jsonl) counts wall time of each stage; time spent waiting for
other jobs to free memory (never pre-empted) is recorded separately. The original study's caps (6 GPU hours, 4 CPU
hours) are reported for reference and are not enforced on readers.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from contextlib import contextmanager

from experiments.runtime import load_protocol, port_identity

from . import config as cfg

LEDGER = "compute_ledger.jsonl"


class R40Stop(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(f"{status}: {message}")
        self.status, self.message = status, message


def stop(ok: bool, message: str, status: str = "BLOCKED") -> None:
    if not ok:
        raise R40Stop(status, message)


def verify_protocol(confirm: bool = False) -> dict:
    """The distributed protocol (integrity manifest, FROZEN, identifier) and, for confirmation stages, the local lock 2."""
    proto = load_protocol(cfg.PROTOCOL_JSON)
    stop(proto.get("protocol_id") == cfg.PROTOCOL_ID, "unexpected protocol identifier")
    proto["port_manifest_sha256"] = port_identity()
    if confirm:
        stop(cfg.LOCK2_JSON.exists(), "local second lock missing: run `select` on the development fits first; "
                                      "confirmation outcomes stay sealed until then")
        lock2 = json.loads(cfg.LOCK2_JSON.read_text())
        stop(lock2.get("status") == "LOCKED" and lock2.get("protocol_id") == cfg.PROTOCOL_ID,
             "local second lock not in LOCKED state")
        proto["lock2"] = lock2
    return proto


def environment() -> dict:
    import numpy
    import scipy
    import sklearn
    import torch
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


# ------------------------------------------------------------------ compute record (workspace)
def ledger_entries() -> list[dict]:
    f = cfg.SCRATCH / LEDGER
    return [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()] if f.exists() else []


def ledger_totals() -> dict:
    e = ledger_entries()
    busy = lambda x: x["wall_s"] - x.get("idle_s", 0.0)  # noqa: E731
    gpu = sum(busy(x) for x in e if x["device"] == "gpu") / 3600.0
    cpu = sum(busy(x) for x in e if x["device"] == "cpu") / 3600.0
    return {"gpu_hours": gpu, "cpu_hours": cpu,
            "cpu_worker_hours": sum(busy(x) * x.get("workers", 1) for x in e if x["device"] == "cpu") / 3600.0,
            "idle_waiting_hours_not_counted": sum(x.get("idle_s", 0.0) for x in e) / 3600.0,
            "n_jobs": len(e), "original_study_caps_not_enforced": {"gpu_hours": cfg.CAP_GPU_H, "cpu_hours": cfg.CAP_CPU_H}}


@contextmanager
def job(name: str, device: str, workers: int = 1, record: bool = True):
    """Times a stage and appends it to the compute record (also when it fails). The yielded dict takes "idle_s"."""
    assert device in ("gpu", "cpu")
    t0, start, state = time.time(), dt.datetime.now(dt.timezone.utc).isoformat(), {"idle_s": 0.0}
    try:
        yield state
    finally:
        if record:
            cfg.SCRATCH.mkdir(parents=True, exist_ok=True)
            with open(cfg.SCRATCH / LEDGER, "a") as fh:
                fh.write(json.dumps({"job": name, "device": device, "workers": workers, "start_utc": start,
                                     "wall_s": time.time() - t0, "idle_s": float(state["idle_s"])}) + "\n")


def log(msg: str, name: str = "R40_run.log") -> None:
    line = f"{dt.datetime.now(dt.timezone.utc).isoformat()} {msg}"
    print(line, flush=True)
    cfg.SCRATCH.mkdir(parents=True, exist_ok=True)
    with open(cfg.SCRATCH / name, "a") as fh:
        fh.write(line + "\n")


def wait_for_gpu(min_free_gb: float = 10.0, min_host_mb: int = 4096, max_wait_s: int = 3 * 3600) -> dict:
    """Never pre-empt other jobs: wait until enough GPU and host memory is free (the R7-C6 rule)."""
    import torch

    from experiments.pmis_g2 import g3
    t0, last = time.time(), 0.0
    while True:
        free, _ = torch.cuda.mem_get_info()
        st = g3.resource_state()
        if free / 2**30 >= min_free_gb and st["mem_available_mb"] >= min_host_mb and not (st["psi_full_avg10"] > 5.0):
            return {"gpu_free_gb": free / 2**30, "waited_s": time.time() - t0, **st}
        stop(time.time() - t0 <= max_wait_s, "GPU/host resources unavailable (not pre-empting)", "STOPPED_RESOURCE")
        if time.time() - last > 600:
            log(f"waiting for resources: gpu free {free / 2**30:.1f} GB, host avail {st['mem_available_mb']} MB")
            last = time.time()
        time.sleep(60)


def gpu_setup(memory_cap_gb: float = 7.5):
    """Deterministic CUDA on the device chosen with `python -m experiments --cuda-device N` (default 0)."""
    import os

    import torch

    from experiments.gpu_resources import select_device
    dev = select_device()
    try:
        os.nice(10)
    except OSError:
        pass
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    _, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.0, memory_cap_gb * 2**30 / total))
    return torch, dev, torch.cuda.get_device_name(dev)
