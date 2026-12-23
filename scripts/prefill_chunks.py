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
