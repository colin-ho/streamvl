"""Sequential wall time accounting. Concurrent decoder time is separate."""
from collections import Counter
from time import perf_counter


class StageTimer:
    def __init__(self, sync, clock=perf_counter):
        self.sync, self.clock = sync, clock
        self.rows = []

    def start(self):
        self.ms = Counter()
        self.sync()
        self.begin = self.last = self.clock()

    def mark(self, name, *, drain=False):
        if drain:
            self.sync()
        now = self.clock()
        self.ms[name] += (now - self.last) * 1000
        self.last = now

    def encode(self, timings):
        self.ms.update(timings)

    def finish(self, video, groups, questions, decode_ms):
        self.mark("cleanup", drain=True)
        # Pair timings are nested in encode_wall. Account for stack and loop once.
        other = self.ms.pop("encode_wall") - sum(self.ms[k] for k in
                                                ("preprocess", "transfer", "vision"))
        self.ms["encode_other"] = other
        total = (self.last - self.begin) * 1000
        if other < -0.001 or abs(sum(self.ms.values()) - total) > 0.001:
            raise ValueError("stage times do not reconcile")
        self.rows.append(dict(video=video, groups=groups, questions=questions,
                              total_ms=total, decode_worker_ms=decode_ms, ms=dict(self.ms)))
