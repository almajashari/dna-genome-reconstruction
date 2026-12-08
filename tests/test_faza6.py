"""Faza 6 tests: repeat-aware layout and the misjoin metric."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.evaluate import GenomeAnchors, misjoins, count_misjoins  # noqa: E402
from dna.graph import OverlapGraph  # noqa: E402
from dna.index import indexed_overlaps  # noqa: E402
from dna.seqio import ReadSet, encode, revcomp  # noqa: E402

rng = np.random.default_rng(1)


def rand_seq(n):
    return "".join(rng.choice(list("ACGT"), n))


def test_misjoin_metric():
    g = rand_seq(20000)
    ga = GenomeAnchors(encode(g))
    assert misjoins(encode(g[1000:6000]), ga) == []                       # correct
    assert misjoins(encode(revcomp(g[1000:6000])), ga) == []              # correct, other strand
    chim = g[1000:3000] + g[12000:14000]                                  # two distant pieces
    br = misjoins(encode(chim), ga)
    assert len(br) == 1 and abs(br[0] - 2000) < 100
    inv = g[1000:3000] + revcomp(g[3000:5000])                           # strand switch
    assert len(misjoins(encode(inv), ga)) == 1


def repeat_genome_reads(rep_len=400, coverage=25, read_len=150):
    """Error-free reads from a genome with two identical copies of a repeat that
    is longer than a read: A R B R C.  The layout cannot know whether A
    continues into B or C."""
    A, B, C, R = rand_seq(1500), rand_seq(1500), rand_seq(1500), rand_seq(rep_len)
    g = A + R + B + R + C
    n = int(coverage * len(g) / read_len)
    starts = rng.integers(0, len(g) - read_len, size=n)
    seqs, names = [], []
    for i, s in enumerate(starts):
        r = g[s:s + read_len]
        strand = "-" if rng.random() < 0.5 else "+"
        seqs.append(revcomp(r) if strand == "-" else r)
        names.append(f"r{i}_pos{s}_{strand}")
    return g, ReadSet(names, seqs)


def test_repeat_aware_layout_avoids_misjoins():
    bad_plain = 0
    for _ in range(5):
        g, reads = repeat_genome_reads()
        ovl, _ = indexed_overlaps(reads, max_error=0.0)
        G = OverlapGraph(reads, ovl)
        assert G.stats["branching_nodes"] > 0            # the repeat creates branches
        plain, _ = G.contigs(dominance=0.0)
        safe, _ = G.contigs(dominance=0.2)
        bad_plain += count_misjoins(plain, g)[0]
        assert count_misjoins(safe, g)[0] == 0            # never a chimeric join
    assert bad_plain > 0                                  # while plain greedy does make them


def test_dominance_zero_is_plain_greedy():
    g, reads = repeat_genome_reads()
    G = OverlapGraph(reads, indexed_overlaps(reads, max_error=0.0)[0])
    assert G.ambiguous_edges(0.0).sum() == 0
    assert G.ambiguous_edges(1.0).sum() >= G.ambiguous_edges(0.2).sum() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
