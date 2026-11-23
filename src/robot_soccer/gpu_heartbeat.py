"""Keep the GPU's utilization reading up while training leaves it idle,
from inside the training process.

Torch (NYU HPC) cancels A100 jobs whose GPU utilization stays under 50%,
and Isaac Lab training at a few thousand environments spends half its time
in CPU-side Python with the GPU idle.  A load in a separate process cannot
fill those gaps: without MPS the GPU time-slices between processes, so the
load stalls training (2026-11-09: 117k -> 39k robot steps/s).  Kernels of
one process on different streams do run side by side, so this keeps one
tiny kernel (``torch.cuda._sleep``: one thread spinning, a sliver of one
SM) running at all times on a stream of its own, from a daemon thread.
NVML's utilization (the share of time any kernel runs) then reads ~100%
while training keeps all but a sliver of one SM.

The cost: a whole-device synchronize waits for the filler kernels queued at
that moment (at most ``kernels_queued * kernel_seconds``).
"""

from __future__ import annotations

import collections
import threading

import torch


class GpuHeartbeat:
    """A daemon thread keeping ``kernels_queued`` spin kernels of
    ``kernel_seconds`` each queued on a stream of their own on ``device``."""

    def __init__(self, device: str, kernel_seconds: float = 0.002, kernels_queued: int = 4) -> None:
        self.device = torch.device(device)
        self.kernel_seconds = kernel_seconds
        self.kernels_queued = kernels_queued
        self.cycles = 0
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-heartbeat", daemon=True)

    def start(self) -> GpuHeartbeat:
        """Measure the spin rate, then start the thread."""

        stream = torch.cuda.Stream(self.device)
        with torch.cuda.stream(stream):
            calibration = 100_000_000
            torch.cuda._sleep(calibration // 100)  # warm up
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            torch.cuda._sleep(calibration)
            end.record(stream)
            end.synchronize()
        self.cycles = max(1, int(calibration * self.kernel_seconds / (begin.elapsed_time(end) / 1000.0)))
        self._stream = stream
        self._thread.start()
        print(
            f"[gpu_heartbeat] on {self.device}: {self.kernels_queued} x {self.kernel_seconds * 1000:.1f} ms "
            f"kernels queued ({self.cycles} cycles each)",
            flush=True,
        )
        return self

    def stop(self) -> None:
        self._stopping.set()
        self._thread.join()

    def _run(self) -> None:
        queued: collections.deque[torch.cuda.Event] = collections.deque()
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            while not self._stopping.is_set():
                while len(queued) < self.kernels_queued:
                    torch.cuda._sleep(self.cycles)
                    # A blocking event waits without holding the GIL or
                    # spinning a CPU core.
                    event = torch.cuda.Event(blocking=True)
                    event.record(self._stream)
                    queued.append(event)
                queued.popleft().synchronize()
            while queued:
                queued.popleft().synchronize()


def start_if_wanted(enabled: bool, device: str) -> GpuHeartbeat | None:
    """The heartbeat for a training or evaluation process on ``device``:
    started when ``enabled`` (``--gpu-heartbeat``, on by default) and the
    device is CUDA, else None (CPU runs and tests need none)."""

    if not enabled or not str(device).startswith("cuda"):
        return None
    return GpuHeartbeat(device).start()
