"""The recordings in evals/latency still give the published numbers."""
from pytest import approx

from scripts.latency_report import (RECORDED, by_length, captions, curve, sampling, scheduling, stall,
                                    starts)


def test_curve():
    assert len(curve(RECORDED)) == 21
    for field, want in (("ttft", [1079, 673, 418, 40]), ("total", [1450, 1026, 772, 390])):
        got = by_length(RECORDED, field)[60]
        assert [round(got[m]) for m in ("reference", "fla", "vision", "memory")] == want


def test_captions_and_ingestion():
    got = captions(RECORDED)
    keys = ("first_token_ms", "token_gap_ms", "complete_ms", "ingest_first_minute_ms", "ingest_ten_minutes_ms")
    for name, want in (("embeddings", (400, 32.2, 912, 15.4, 17.5)), ("state", (52, 31.9, 569, 69.9, 76.8))):
        assert got[name]["captions"] == 9 and got[name]["all_finished"]
        assert [got[name][k] for k in keys] == approx(want, abs=.5)


def test_attention_stall():
    got = stall(RECORDED)
    assert got["auto"]["new_ms"] > 380 > 1 > got["auto"]["repeat_ms"]
    assert got["flash"]["new_ms"] < .1


def test_scheduling():
    got = scheduling(RECORDED, 64)
    assert (round(got["finish"]["max_pair_delay_ms"]), round(got["interleave"]["max_pair_delay_ms"])) == (2201, 142)
    assert (round(got["finish"]["max_token_gap_ms"]), round(got["interleave"]["max_token_gap_ms"])) == (43, 130)


def test_starting_points():
    assert [round(x) for x in starts(RECORDED).values()] == [1409, 702, 409, 67]


def test_sampling():
    got = sampling(RECORDED)
    assert [round(got[f, 1080]["ms_per_second"]) for f in (2, 1)] == [55, 27]
    assert [round(got[f, 1080]["ttft"]) for f in (2, 1)] == [42, 95]
