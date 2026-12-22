"""Replay a recorded stream at real-time speed while answering questions.

A feeder thread releases each frame pair when its second frame would have been
captured. One worker shares the GPU between new pairs and questions, in arrival
order. The policies differ in what happens when a pair arrives mid-answer:
"finish" makes it wait for the whole answer, "interleave" pauses the answer.
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .memory import Answer
from .video import PAIR


@dataclass
class Log:
    """Times are seconds since replay began. Video time runs on the same clock."""
    pairs: list = field(default_factory=list)      # (available, started, finished)
    questions: list = field(default_factory=list)  # dicts
    dropped: list = field(default_factory=list)    # pair indices
    max_queue: int = 0
    seconds: float = 0.0

    @property
    def busy(self):
        return (sum(f - s for _, s, f in self.pairs)
                + sum(sum(q["work"]) for q in self.questions))


class Feeder(threading.Thread):
    """Release pairs on schedule into a bounded queue, dropping the oldest if full."""

    def __init__(self, source, fps, limit, log):
        super().__init__(daemon=True)
        self.source, self.fps, self.limit, self.log = source, fps, limit, log
        self.queue, self.wake, self.ready = deque(), threading.Condition(), threading.Event()
        self.origin, self.finished, self.error = None, False, None

    def run(self):
        try:
            first = None
            for index, frames in self.source:
                if first is None:
                    first = index
                    self.origin = time.perf_counter()  # decoding has started; start the clock
                    self.ready.set()
                available = ((index - first) * PAIR + PAIR - 1) / self.fps
                time.sleep(max(0, self.origin + available - time.perf_counter()))
                with self.wake:
                    if len(self.queue) == self.limit:
                        self.log.dropped.append(self.queue.popleft()[1])
                    self.queue.append((available, index, frames))
                    self.log.max_queue = max(self.log.max_queue, len(self.queue))
                    self.wake.notify()
        except Exception as error:
            self.error = error
        finally:
            with self.wake:
                self.finished = True
                self.ready.set()
                self.wake.notify()


def replay(session, source, questions, policy="interleave", queue_limit=16, answer=Answer):
    """Play `source` in real time. `questions` holds (arrival, text, max_new_tokens)."""
    if policy not in ("finish", "interleave"):
        raise ValueError(policy)
    log, waiting = Log(), deque(sorted(questions))
    feeder = Feeder(source, session.fps, queue_limit, log)
    feeder.start()
    feeder.ready.wait()
    clock = lambda: time.perf_counter() - feeder.origin

    def take_pair(before=float("inf")):
        with feeder.wake:
            if feeder.queue and feeder.queue[0][0] <= before:
                return feeder.queue.popleft()

    def ingest(item):
        available, index, frames = item
        started = clock()
        session.add_pair(index, frames)
        log.pairs.append((available, started, clock()))

    def respond(arrival, text, max_new_tokens):
        started = clock()
        current = answer(session, text, max_new_tokens)
        record = {"arrival": arrival, "started": started, "question": text,
                  "newest_pair": session.newest, "tokens": [], "work": [], "pauses": 0}
        log.questions.append(record)
        while not current.done:
            item = take_pair() if policy == "interleave" and record["tokens"] else None
            if item:
                current.pause()
                while item:
                    ingest(item)
                    item = take_pair()
                current.resume()
                record["pauses"] += 1
            t = clock() if record["tokens"] else started
            current.step()
            record["tokens"].append(clock())
            record["work"].append(record["tokens"][-1] - t)
        record["text"] = current.text

    while True:
        if feeder.error:
            raise feeder.error
        now = clock()
        due = waiting[0][0] if waiting else float("inf")
        item = take_pair(before=due)  # arrival order
        if item:
            ingest(item)
        elif due <= now:
            respond(*waiting.popleft())
        else:
            with feeder.wake:
                if not feeder.queue:
                    if feeder.finished:
                        break  # the stream ended; questions due later are never asked
                    feeder.wake.wait(timeout=min(1.0, due - now))
    log.seconds = clock()
    return log
