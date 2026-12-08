"""Faza 3 tests: minimizers, the inverted index and candidate generation."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.evaluate import true_overlap_keys, pair_recall  # noqa: E402
from dna.index import MinimizerIndex, candidate_pairs, indexed_overlaps  # noqa: E402
from dna.minimizer import minimizers, kmer_hashes, INVALID  # noqa: E402
from dna.naive import all_pairs_overlaps, greedy_merge  # noqa: E402
from dna.seqio import encode, read_reads  # noqa: E402
from dna.simulate import simulate  # noqa: E402

rng = np.random.default_rng(0)


def rand_seq(n):
    return "".join(rng.choice(list("ACGT"), n))


def test_kmer_hash_skips_N():
    h = kmer_hashes(encode("ACGTNACGTACGT"), 4)
    assert h[0] != INVALID and all(h[t] == INVALID for t in range(1, 5)) and h[5] != INVALID
    assert h[0] == h[5]                                  # same k-mer, same hash


def test_minimizer_guarantee():
    """Two sequences sharing an exact substring of length >= w + k - 1 must
    share at least one minimizer, wherever the substring is placed."""
    k, w = 15, 5
    for _ in range(50):
        shared = rand_seq(w + k - 1)
        x = rand_seq(rng.integers(0, 80)) + shared + rand_seq(rng.integers(0, 80))
        y = rand_seq(rng.integers(0, 80)) + shared + rand_seq(rng.integers(0, 80))
        hx, _ = minimizers(encode(x), k, w)
        hy, _ = minimizers(encode(y), k, w)
        assert set(hx.tolist()) & set(hy.tolist())


def test_minimizer_density():
    """About 2 / (w + 1) of the k-mers are kept."""
    s = encode(rand_seq(20000))
    for w in (5, 10):
        h, _ = minimizers(s, 15, w)
        assert abs(len(h) / len(s) - 2 / (w + 1)) < 0.03


def test_candidates_find_true_overlaps():
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=10000, coverage=20, dup_frac=0, seed=3)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        truth = true_overlap_keys(reads, 60)
        idx = MinimizerIndex(reads, 15, 5)
        A, B, S, D, C, _ = candidate_pairs(reads, idx, max_cand=1000)   # no cap
        assert pair_recall(truth, A, B, len(reads)) > 0.97
        n = len(reads)
        assert len(A) < 0.05 * n * (n - 1)               # far fewer than all pairs


def test_indexed_equals_naive_without_errors():
    """On error-free reads the indexed method gives the same reconstruction."""
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=3000, coverage=25, sub_rate=0, ins_rate=0, del_rate=0,
                 repeat_count=0, dup_frac=0, uneven=False, seed=2)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        c1, _ = greedy_merge(reads, all_pairs_overlaps(reads, 40, 0.0)[0])
        c2, _ = greedy_merge(reads, indexed_overlaps(reads, max_error=0.0)[0])
        assert len(c1) == len(c2) == 1 and len(c1[0]) == len(c2[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
