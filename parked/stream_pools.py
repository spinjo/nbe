"""Parallel execution pools for the per-process collision loop, as they stood before removal.

`Bath` used to build one of these and hand it the process list; the loop now calls
`proc.collision_contribution(...)` directly, serially. The pools were never wired to a live
`execute` call site, so nothing here has been exercised in a long time -- it is archived rather than
deleted because a genuinely multi-process bath (many neff mixing terms) is the case that would want
it back.

To reinstate: give `CollisionTerm` back the `Task` base (`set_kwargs` + `_execute`), construct a pool
in `Bath.__init__` from a `num_streams` config key, and replace the serial `for proc in procs` loop
in `get_collision_step_term` / `get_collision_breakdown` with `pool.execute(procs)`.

Two caveats that were true then and still are: the thread pools are NOT reproducible for
num_workers > 1, and the madspace `Context` is not race-safe, so flows must still be built serially
(that is what `Bath._ensure_madnis` is for).
"""

from concurrent.futures import ThreadPoolExecutor

import torch


class Task:
    """Base for a unit of work a pool can run, optionally on a given CUDA stream."""

    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is None:
            return self._execute(**kwargs)
        else:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        # CollisionTerm's implementation: the pool passes the outer leg and the inner-MC budget
        # through set_kwargs, because Task.execute takes no positional arguments.
        y1 = self.kwargs["y1"]
        nsamples = self.kwargs["nsamples"]
        return self.collision_contribution(nsamples, y1=y1)


class CPUThreadPool:
    # not reproducible for num_workers>1
    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self.threads_per_worker = max(1, torch.get_num_threads() // num_workers)
        self.executor = ThreadPoolExecutor(max_workers=num_workers, initializer=self._init_worker)

    def __repr__(self):
        return (
            f"CPUThreadPool(num_workers={self.executor._max_workers}, "
            f"threads_per_worker={self.threads_per_worker})"
        )

    def _init_worker(self):
        torch.set_num_threads(self.threads_per_worker)

    def execute(self, processes: list):
        futures = [self.executor.submit(proc.execute) for proc in processes]
        for f in futures:
            f.result()


class CUDAStreamPool:
    def __init__(self, num_streams: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_streams)]

    def __repr__(self):
        return f"CUDAStreamPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        caller = torch.cuda.current_stream(self.device)
        used = []
        for i, proc in enumerate(processes):
            stream = self.streams[i % len(self.streams)]
            if stream not in used:
                stream.wait_stream(caller)
                used.append(stream)
            proc.execute(stream=stream)
        for stream in used:
            caller.wait_stream(stream)


class CUDAStreamThreadPool:
    # not reproducible for num_workers>1
    def __init__(self, num_workers: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_workers)]
        self.executor = ThreadPoolExecutor(max_workers=num_workers)

    def __repr__(self):
        return f"CUDAStreamThreadPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        caller = torch.cuda.current_stream(self.device)
        for stream in self.streams:
            stream.wait_stream(caller)
        futures = [
            self.executor.submit(proc.execute, stream=self.streams[i % len(self.streams)])
            for i, proc in enumerate(processes)
        ]
        for f in futures:
            f.result()
        for stream in self.streams:
            caller.wait_stream(stream)
