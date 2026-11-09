"""Exclusive per-stage wall-clock timing for the realtime pipeline.

Optional CUDA synchronization is supplied by the caller. Without it, values
measure host-side call durations, not isolated GPU execution durations.
"""
from contextlib import contextmanager
from time import perf_counter


class FrameProfiler:
    stages = ('cano', 'pose', 'tran', 'physics', 'transfer', 'view')

    def __init__(self, enabled=True, synchronize=None, interval=1.0, clock=perf_counter):
        self.enabled = enabled
        self.synchronize = synchronize
        self.interval = interval
        self.clock = clock
        self.reset()

    def reset(self):
        self.frame = {}
        self.stack = []
        self.frame_started = None
        self.window_started = None
        self.phase = None
        self.count = 0
        self.sums = {}

    def begin_frame(self):
        # An uncommitted frame (FGP warmup/invalid packet/no output) is discarded.
        self.frame = {}
        self.stack = []
        self.frame_started = self.clock() if self.enabled else None

    def start(self, name):
        if not self.enabled:
            return
        if self.synchronize:
            self.synchronize()
        self.stack.append([name, self.clock(), 0.0])

    def stop(self, name):
        if not self.enabled:
            return
        if self.synchronize:
            self.synchronize()
        ended = self.clock()
        active, started, children = self.stack.pop()
        if active != name:
            raise RuntimeError('Unbalanced profiling scopes')
        elapsed = ended-started
        self.frame[name] = self.frame.get(name, 0.0)+max(0.0, elapsed-children)*1000
        if self.stack:
            self.stack[-1][2] += elapsed

    @contextmanager
    def measure(self, name):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def call(self, name, function, *args, **kwargs):
        if not self.enabled:
            return function(*args, **kwargs)
        with self.measure(name):
            return function(*args, **kwargs)

    def commit(self, phase='tracking'):
        if not self.enabled:
            return None
        if self.stack:
            raise RuntimeError('Profiling scope left open at frame completion')
        now = self.clock()
        if self.window_started is None or phase != self.phase:
            self.window_started = self.frame_started
            self.phase = phase
            self.count = 0
            self.sums = {}
        self.count += 1
        values = {name: self.frame.get(name, 0.0) for name in self.stages}
        values['pipeline'] = (now-self.frame_started)*1000
        values['other'] = max(0.0, values['pipeline']-sum(values[name] for name in self.stages))
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0.0)+value
        elapsed = now-self.window_started
        if elapsed < self.interval:
            return None
        result = {name: value/self.count for name, value in self.sums.items()}
        result.update(fps=self.count/max(elapsed, 1e-9), frames=self.count, phase=self.phase,
                      timing='sync' if self.synchronize else 'host')
        self.window_started = now
        self.count = 0
        self.sums = {}
        return result

    @staticmethod
    def format(result):
        stages = ' | '.join(f'{name}: {result[name]:.2f} ms' for name in FrameProfiler.stages)
        return (f"[PERF {result['timing']}/{result['phase']}, n={result['frames']}] "
                f"FPS: {result['fps']:.2f} | {stages} | other: {result['other']:.2f} ms "
                f"| pipeline: {result['pipeline']:.2f} ms")
