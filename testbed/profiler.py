"""C9 Cost Profiler: per-episode GPU energy and peak memory (NVML), plus TTFT and tokens/s from
llama-server's timings (already in each StepRow).

M1 measures one episode per configuration on a shared Colab GPU, so the numbers are a smoke test of
the protocol, not cost results (those need the exclusive-node protocol of M6). Energy uses NVML's
total-energy counter delta, the estimator the S6 spike validated against sampled power.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


def _visible_handle(pynvml, index: int):
    """NVML ignores CUDA_VISIBLE_DEVICES; map the process's visible GPU to its physical handle (Slurm sets it)."""
    import os
    vis = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if index < len(vis):
        v = vis[index]
        if v.startswith(("GPU-", "MIG-")):
            return pynvml.nvmlDeviceGetHandleByUUID(v)
        return pynvml.nvmlDeviceGetHandleByIndex(int(v))
    return pynvml.nvmlDeviceGetHandleByIndex(index)


class GpuMeter:
    """Context manager: ``with GpuMeter() as m: ...; m.energy_j, m.peak_mib`` (None when no NVML/GPU)."""

    def __init__(self, index: int = 0, period_s: float = 0.2):
        self.index, self.period_s = index, period_s
        self.energy_j: Optional[float] = None
        self.peak_mib: Optional[float] = None
        self._nvml = None
        self._h = None
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def __enter__(self) -> "GpuMeter":
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = _visible_handle(pynvml, self.index)
            self._e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._h)   # mJ
            self.peak_mib = 0.0
            self._t = threading.Thread(target=self._sample, daemon=True)
            self._t.start()
        except Exception:
            self._nvml = None
        return self

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                used = self._nvml.nvmlDeviceGetMemoryInfo(self._h).used / 2**20
                self.peak_mib = max(self.peak_mib or 0.0, used)
            except Exception:
                pass
            time.sleep(self.period_s)

    def __exit__(self, *exc) -> None:
        if not self._nvml:
            return
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)
        try:
            self.energy_j = (self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._h) - self._e0) / 1000.0
        except Exception:
            self.energy_j = None
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


def step_costs(steps) -> dict:
    """TTFT and decode tokens/s summarised over a DataFrame of StepRows."""
    s = steps.dropna(subset=["decode_ms"])
    s = s[s["decode_ms"] > 0]
    tok_s = (s["completion_tokens"] / (s["decode_ms"] / 1000.0)) if len(s) else s["decode_ms"]
    return {
        "steps": int(len(steps)),
        "ttft_ms_median": float(steps["ttft_ms"].median()) if len(steps) else None,
        "decode_tok_s_median": float(tok_s.median()) if len(s) else None,
        "completion_tokens_total": int(steps["completion_tokens"].sum()),
    }


# ---------------------------------------------------------------- C4 additions (docs/m3_c4_plan.md §3.6, §6.2)
def read_vm_hwm(pid: int, proc_root: str = "/proc") -> Optional[int]:
    """Peak resident set of a live process in bytes (``VmHWM`` in /proc/<pid>/status, the kernel's own high-water
    mark over the process's lifetime); None where /proc has no such entry (macOS, an exited process)."""
    try:
        with open(f"{proc_root}/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024          # the kernel reports kB
    except (OSError, ValueError, IndexError):
        return None
    return None


class ServerMeter:
    """Peak memory of the llama-server processes of one C4 block: GPU memory per process (NVML, sampled every
    ``period_s``) and peak resident set (VmHWM, read by ``peaks()`` while the servers still run). R2c's two servers
    are summed. ``with ServerMeter(pids, gpu=True) as m: ...; m.peaks()``."""

    def __init__(self, pids: list[int], gpu: bool = True, index: int = 0, period_s: float = 0.5,
                 proc_root: str = "/proc"):
        self.pids, self.gpu, self.index, self.period_s, self.proc_root = list(pids), gpu, index, period_s, proc_root
        self.gpu_peak: dict[int, Optional[int]] = {p: None for p in self.pids}
        self._nvml = None
        self._h = None
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def __enter__(self) -> "ServerMeter":
        if self.gpu:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
                self._h = _visible_handle(pynvml, self.index)
                self._sample_once()
                self._t = threading.Thread(target=self._sample, daemon=True)
                self._t.start()
            except Exception:
                self._nvml = None
        return self

    def _sample_once(self) -> None:
        try:
            procs = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._h)
        except Exception:
            return
        for p in procs:
            used = getattr(p, "usedGpuMemory", None)    # None when the driver cannot attribute memory
            if p.pid in self.gpu_peak and used is not None:
                self.gpu_peak[p.pid] = max(self.gpu_peak[p.pid] or 0, int(used))

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            time.sleep(self.period_s)

    def peaks(self) -> dict:
        """Call before the servers stop. Totals are None unless every server has a value."""
        if self._nvml:
            self._sample_once()
        rss = {p: read_vm_hwm(p, self.proc_root) for p in self.pids}
        def total(d):
            return sum(d.values()) if d and all(v is not None for v in d.values()) else None
        return {"gpu_bytes": {str(p): v for p, v in self.gpu_peak.items()} if self._nvml else None,
                "gpu_bytes_total": total(self.gpu_peak) if self._nvml else None,
                "rss_hwm_bytes": {str(p): v for p, v in rss.items()},
                "rss_hwm_bytes_total": total(rss)}

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)
        if self._nvml:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass


def idle_power(seconds: float, index: int = 0) -> Optional[dict]:
    """GPU power over an idle window (plan §3.3: 30 s after a block's episodes, servers still loaded): the NVML
    energy counter's delta divided by the window. Reported next to the energy per step, not subtracted from it.
    None without NVML or a GPU."""
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        h = _visible_handle(pynvml, index)
        e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.time()
        time.sleep(seconds)
        e1, t1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.time()
        energy_j = (e1 - e0) / 1000.0                                   # mJ -> J
        return {"seconds": round(t1 - t0, 3), "energy_j": energy_j, "mean_w": energy_j / (t1 - t0)}
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
