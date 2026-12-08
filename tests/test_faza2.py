"""Faza 2 tests: full overlap DP and the naive all-pairs baseline."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.align import overlap_dp, MATCH, MISMATCH, GAP  # noqa: E402
from dna.evaluate import edit_distance, myers  # noqa: E402
from dna.naive import all_pairs_overlaps, greedy_merge  # noqa: E402
from dna.overlap import DOVE_AB, DOVE_BA, B_IN_A, A_IN_B  # noqa: E402
from dna.seqio import encode, decode, revcomp, read_reads, read_fasta  # noqa: E402
from dna.simulate import simulate  # noqa: E402

rng = np.random.default_rng(0)


def rand_seq(n):
    return "".join(rng.choice(list("ACGT"), n))


def slow_overlap_score(x, y):
    """Textbook O(n*m) overlap alignment in pure Python (reference)."""
    n, m = len(x), len(y)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = max(D[i - 1][j - 1] + (MATCH if x[i - 1] == y[j - 1] else MISMATCH),
                          D[i - 1][j] + GAP, D[i][j - 1] + GAP)
    return max(max(D[n]), max(D[i][m] for i in range(n + 1)))


def naive_ed(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def test_overlap_dp_score_matches_reference():
    for _ in range(40):
        x, y = rand_seq(rng.integers(5, 40)), rand_seq(rng.integers(5, 40))
        assert overlap_dp(encode(x), encode(y))[0] == slow_overlap_score(x, y)


def test_overlap_dp_coordinates():
    g = rand_seq(300)
    score, ed, si, ei, sj, ej = overlap_dp(encode(g[:150]), encode(g[100:250]))
    assert (ed, si, ei, sj, ej) == (0, 100, 150, 0, 50)        # suffix of x = prefix of y
    score, ed, si, ei, sj, ej = overlap_dp(encode(g[100:250]), encode(g[:150]))
    assert (ed, si, ei, sj, ej) == (0, 0, 50, 100, 150)        # the opposite
    score, ed, si, ei, sj, ej = overlap_dp(encode(g[:200]), encode(g[50:120]))
    assert (ed, si, ei, sj, ej) == (0, 50, 120, 0, 70)         # y inside x


def test_myers_edit_distance():
    for _ in range(40):
        a, b = rand_seq(rng.integers(0, 60)), rand_seq(rng.integers(0, 60))
        assert edit_distance(a, b) == naive_ed(a, b)
    t = rand_seq(500)
    assert myers(t[200:260], t)[0] == 0                          # exact substring found


def test_overlap_kinds_and_orientation():
    g = rand_seq(400)
    from dna.seqio import ReadSet
    reads = ReadSet(["a", "b", "c", "d"],
                    [g[0:150], g[100:250], revcomp(g[200:350]), g[20:100]])
    ovl, comps = all_pairs_overlaps(reads, min_overlap=30, max_error=0.0)
    assert comps == 4 * 3
    kinds = {(int(a), int(b)): (int(k), int(s)) for a, b, k, s in
             zip(ovl.a, ovl.b, ovl.kind, ovl.s)}
    assert kinds[(0, 1)][0] in (DOVE_AB, DOVE_BA)
    assert kinds[(1, 2)][1] == 1                                 # needs reverse complement
    assert kinds[(0, 3)][0] == B_IN_A                            # d lies inside a


def test_error_free_reads_reconstruct_genome():
    """Without errors, repeats or mutations the naive method must rebuild the
    genome exactly (up to orientation and the uncovered genome ends)."""
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=3000, coverage=25, sub_rate=0, ins_rate=0, del_rate=0,
                 repeat_count=0, dup_frac=0, uneven=False, seed=2)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        genome = read_fasta(os.path.join(d, "sample.fasta"))[0][1]
        ovl, _ = all_pairs_overlaps(reads, 40, 0.0)
        contigs, _ = greedy_merge(reads, ovl)
        best = decode(contigs[0])
        assert len(contigs) == 1
        assert best in genome or revcomp(best) in genome
        assert len(best) > 0.97 * len(genome)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
