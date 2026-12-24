"""Whole-group scheduling within one question prefix."""
FIXED = (1, 2, 4, 8, 16)
BUDGET = (880, 1760, 3520)


def batches(start, counts, *, groups=None, target=None):
    """Flush after reaching a target, then flush any remainder at the question."""
    if (groups is None) == (target is None) or start < 0:
        raise ValueError("choose one scheduling rule")
    if (groups if groups is not None else target) < 1:
        raise ValueError("positive limit required")
    left = stop = start
    running = 0
    for stop, count in enumerate(counts, start + 1):
        if count < 0:
            raise ValueError("invalid count")
        running += count
        if ((groups is not None and stop - left >= groups) or
                (target is not None and running >= target)):
            yield range(left, stop)
            left, running = stop, 0
    if stop > left:
        yield range(left, stop)


def configs():
    for size in FIXED:
        for omit in (False,True):
            yield ("omit" if omit else "fresh")+str(size), omit, dict(groups=size)
    for target in BUDGET:
        yield "budget"+str(target), True, dict(target=target)
