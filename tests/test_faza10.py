"""Faza 10 tests: parameters adapted to the data (error rate, coverage)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.index import indexed_overlaps  # noqa: E402
from dna.seqio import read_reads  # noqa: E402
from dna.simulate import simulate  # noqa: E402


def _reads(tmp, name, **kw):
    d = os.path.join(tmp, name)
    simulate(d, genome_length=30_000, seed=5, **kw)
    return read_reads(os.path.join(d, "reads.fastq"))


def test_max_error_follows_the_error_rate():
    with tempfile.TemporaryDirectory() as tmp:
        low = _reads(tmp, "low", sub_rate=0.008, ins_rate=0.002, del_rate=0.002)
        high = _reads(tmp, "high", sub_rate=0.02, ins_rate=0.005, del_rate=0.005)
        _, i_low = indexed_overlaps(low, max_error="auto")
        _, i_high = indexed_overlaps(high, max_error="auto")
    assert 0.015 < i_low["estimated_divergence"] < 0.03          # ~2 x 1.2 %
    assert 0.04 < i_high["estimated_divergence"] < 0.07          # ~2 x 3 %
    assert i_low["max_error"] <= 0.085 and i_high["max_error"] > 0.14


def test_candidate_quota_grows_with_coverage():
    with tempfile.TemporaryDirectory() as tmp:
        c30 = _reads(tmp, "c30", coverage=30)
        c60 = _reads(tmp, "c60", coverage=60)
        _, i30 = indexed_overlaps(c30, max_cand="auto")
        _, i60 = indexed_overlaps(c60, max_cand="auto")
    assert i30["max_candidates"] == 24                            # unchanged default
    assert i60["max_candidates"] > 30


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
