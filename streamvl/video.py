"""Causal frame sampling from a prerecorded video."""
import math

import av
import numpy as np

PAIR = 2  # the model merges two consecutive frames


def sample_frames(path, first, last=None, fps=2, width=640, height=352):
    """Yield (grid index, RGB frame, frames decoded so far) from index `first`.

    The grid is anchored to t=0 of the video. Each grid time gets the newest
    frame already visible at that time, never a future one. Stops before index
    `last`, or at the end of the file.
    """
    def convert(frame):
        return frame.to_ndarray(format="rgb24", width=width, height=height,
                                interpolation="BICUBIC").transpose(2, 0, 1)

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        origin = stream.start_time or 0
        container.seek(origin + int(first / fps / stream.time_base), stream=stream)
        want, decoded, visible = first, 0, None
        for frame in container.decode(stream):
            decoded += 1
            t = float((frame.pts - origin) * stream.time_base)
            while visible is not None and t > want / fps + 1e-6:
                if last is not None and want >= last:
                    return
                yield want, convert(visible), decoded
                want += 1
            visible = frame
        # End of file: the final frame stays visible for one frame interval.
        shown_until = float((visible.pts - origin) * stream.time_base
                            + 1 / stream.average_rate) if visible else 0
        while want / fps < shown_until and (last is None or want < last):
            yield want, convert(visible), decoded
            want += 1


def latest_samples(now, fps):
    """Grid indices of the two newest samples taken strictly before `now` seconds."""
    last = math.ceil(now * fps) - 1
    if last < PAIR - 1:
        raise ValueError(f"fewer than {PAIR} samples before {now} s")
    return last - 1, last


def pair_range(start, end, fps):
    """The frame pairs making up [start, end) seconds."""
    first, last = math.ceil(start * fps), math.ceil(end * fps)
    if first < 0 or first % PAIR or last % PAIR or last <= first:
        raise ValueError("window must cover whole frame pairs (model merges 2 frames)")
    return range(first // PAIR, last // PAIR)


def load_window(path, start, end, fps=2, width=640, height=352):
    """Return frames (T, C, H, W) for [start, end), grid indices, and decode count."""
    pairs = pair_range(start, end, fps)
    first, last = pairs.start * PAIR, pairs.stop * PAIR
    frames, decoded = [], 0
    for _, frame, decoded in sample_frames(path, first, last, fps, width, height):
        frames.append(frame)
        if len(frames) == last - first:
            break
    if len(frames) < last - first:
        raise ValueError(f"video ends before {end}s")
    return np.stack(frames), list(range(first, last)), decoded


def stream_pairs(path, start=0, end=None, fps=2, width=640, height=352):
    """Yield (pair index, frames (2, C, H, W)) in order, as a camera would."""
    first = math.ceil(start * fps)
    if first % PAIR:
        raise ValueError("stream must start on a frame pair")
    last = None if end is None else pair_range(start, end, fps).stop * PAIR
    held = []
    for index, frame, _ in sample_frames(path, first, last, fps, width, height):
        held.append(frame)
        if len(held) == PAIR:
            yield index // PAIR, np.stack(held)
            held = []
