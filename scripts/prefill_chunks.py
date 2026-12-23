"""Bounded offline prefill over newly available groups up to one question."""
def chunks(start, stop, size):
    if start < 0 or stop < start or size < 1:
        raise ValueError("invalid prefill bounds")
    for i in range(start, stop, size):
        yield range(i, min(stop, i + size))


def append_group_batch(session, indices, embeddings):
    session._require_persistent()
    if indices.start != session.newest + 1 or len(indices) != len(embeddings) or not indices:
        raise ValueError("expected one embedding per consecutive unseen group")
    if session.state.length == 0:
        session.memory_start = indices.start
    session._append([session.stamp(i) for i in indices], embeddings)
    session.newest = indices[-1]


DEFAULT_PREFILL = 4


def offline_size(requested=None, *, accuracy_only=True):
    size = (DEFAULT_PREFILL if accuracy_only else 1) if requested is None else requested
    if size not in (1, 4) or (not accuracy_only and size != 1):
        raise ValueError("use 1 or 4 groups for accuracy, 1 for generation timing")
    return size


def check_size(row, expected=None):
    """Unmarked files predate batching. Early accuracy-only files used chunk_size."""
    size = offline_size(row.get("prefill_groups", row.get("chunk_size", 1)))
    if row.get("chunk_size", size) != size or (expected is not None and size != expected):
        raise ValueError("cannot mix prefill sizes within a run or comparison")
    return size
