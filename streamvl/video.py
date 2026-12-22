"""Causal frame sampling from a prerecorded video."""
import math

import av
import numpy as np


def load_window(path, start, end, fps=2, width=640, height=352):
    """Sample [start, end) at `fps`, on a grid anchored to t=0 of the video.

    Each grid time gets the newest frame already visible at that time, so a
    query at `end` never sees the future. Returns uint8 frames (T, C, H, W),
    their grid indices, and how many frames had to be decoded.
    """
    first, last = math.ceil(start * fps), math.ceil(end * fps)
    if first % 2 or (last - first) % 2 or last <= first:
        raise ValueError("window must cover whole frame pairs (model merges 2 frames)")

    frames, decoded, visible = [], 0, None
    want = first

    def emit():
        frames.append(visible.to_ndarray(format="rgb24", width=width, height=height,
                                         interpolation="BICUBIC"))

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        origin = stream.start_time or 0
        container.seek(origin + int(first / fps / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            decoded += 1
            t = float((frame.pts - origin) * stream.time_base)
            while want < last and visible is not None and t > want / fps + 1e-6:
                emit()
                want += 1
            if want == last:
                break
            visible = frame
        # End of file: the final frame stays visible for one frame interval.
        shown_until = float((visible.pts - origin) * stream.time_base
                            + 1 / stream.average_rate) if visible else 0
        while want < last and want / fps < shown_until:
            emit()
            want += 1
    if want < last:
        raise ValueError(f"video ends before {end}s")
    return np.stack(frames).transpose(0, 3, 1, 2), list(range(first, last)), decoded
