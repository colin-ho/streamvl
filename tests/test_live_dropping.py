"""CPU checks. No model needed."""
import pytest

from scripts.live_dropping import KEEP, orders, summarize


def test_second_pass_reverses_the_order():
    assert orders(2) == [KEEP, KEEP[::-1]]


def test_summary_uses_the_minute_before_each_mark():
    def run(keep, scale):
        return dict(keep=keep, pair_ms=[scale] * 60 + [2 * scale] * 60, marks={
            m: dict(ttft=[1, 5, 3], kv=2**30, tokens=10) for m in ("60", "120")})
    got = summarize([run(k, s) for s in (10, 20) for k in KEEP])
    assert got[220]["60"]["ms"] == [10, 20] and got[220]["120"]["ms"] == [20, 40]
    assert got[165]["120"]["median_ms"] == [20, 40]
    assert got[124]["60"]["ttft"] == 3 and got[124]["60"]["kv_gib"] == 1
    with pytest.raises(ValueError):
        summarize([run(220, 1)])
