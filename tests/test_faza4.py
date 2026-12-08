"""Faza 4 tests: banded overlap alignment."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.align import overlap_dp, overlap_banded  # noqa: E402
from dna.seqio import encode  # noqa: E402

rng = np.random.default_rng(0)


def mutate(s, rate):
    out = []
    for c in s:
        u = rng.random()
        if u < rate / 3:
            continue                                   # deletion
        if u < 2 * rate / 3:
            out.append(rng.choice(list("ACGT")))       # insertion
        out.append(rng.choice(list("ACGT")) if rate * 2 / 3 <= u < rate else c)
    return "".join(out)


def random_pair(err):
    g = "".join(rng.choice(list("ACGT"), 400))
    a0 = int(rng.integers(0, 100))
    b0 = a0 + int(rng.integers(-60, 60))
    b0 = min(max(b0, 0), 250)
    x = mutate(g[a0:a0 + 150], err)
    y = mutate(g[b0:b0 + 150], err)
    return encode(x), encode(y), b0 - a0          # y[0] is near x[b0 - a0]


def test_banded_equals_full_with_wide_band():
    """With a band covering the whole matrix the result must be identical."""
    for _ in range(100):
        x, y, d = random_pair(0.03)
        full = overlap_dp(x, y)
        band = overlap_banded(x, y, 0, 10 ** 6)
        assert tuple(band[:6]) == tuple(full)
        assert band[6] == len(x) * (len(y) + 1)       # every cell computed


def test_banded_correct_diagonal_matches_full():
    """With the right diagonal a narrow band finds the same overlap."""
    same = 0
    for _ in range(200):
        x, y, d = random_pair(0.02)
        full = overlap_dp(x, y)
        band = overlap_banded(x, y, d, 20)
        same += tuple(band[:6]) == tuple(full)
        assert band[6] < 0.35 * len(x) * len(y)      # far fewer cells
    assert same >= 190


def test_band_too_narrow_or_wrong_diagonal():
    """A wrong diagonal must not produce a good overlap (the band never sees it)."""
    x, y, d = random_pair(0.0)
    good = overlap_banded(x, y, d, 5)
    wrong = overlap_banded(x, y, d + 60, 5)
    assert good[1] == 0 and wrong[0] < good[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
