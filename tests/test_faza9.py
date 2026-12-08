"""Faza 9 tests: scalable evaluation and statistics."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.evaluate import contig_accuracy  # noqa: E402
from dna.report import genome_alignment_stats, markdown_report, read_statistics  # noqa: E402
from dna.seqio import ReadSet, decode, encode, revcomp_codes  # noqa: E402

rng = np.random.default_rng(9)


def mutate(c, n):
    c = c.copy()
    for p in rng.choice(np.arange(100, len(c) - 100), n, replace=False):
        c[p] = (c[p] + 1) % 4
    return c


def test_anchor_identity_equals_exact_myers():
    g = rng.integers(0, 4, 30000).astype(np.uint8)
    contigs = [mutate(g[1000:9000], 12), revcomp_codes(mutate(g[12000:20000], 7)),
               np.delete(g[22000:28000], [3000, 3001])]
    exact = sum(a["edits"] for a in contig_accuracy(contigs, decode(g)))
    st = genome_alignment_stats(contigs, g)
    assert st["edit_distance"] == exact == 21
    assert abs(st["genome_fraction"] - 22000 / 30000) < 0.001
    assert abs(st["duplication_ratio"] - 1.0) < 0.001


def test_duplication_and_chimera():
    g = rng.integers(0, 4, 30000).astype(np.uint8)
    contigs = [g[0:10000], g[5000:15000], np.concatenate([g[20000:24000], g[1000:2000]])]
    st = genome_alignment_stats(contigs, g)
    assert abs(st["genome_fraction"] - 19000 / 30000) < 0.001
    assert st["duplication_ratio"] > 1.2                  # 5 kb covered twice
    assert 990 <= st["unaligned_bases"] <= 1010           # foreign part of the chimera


def test_read_statistics_and_report():
    reads = ReadSet(["a", "b"], ["ACGT" * 10, "GGCC" * 5], ["I" * 40, "5" * 20])
    s = read_statistics(reads)
    assert s["reads"] == 2 and s["bases"] == 60 and s["mean_read_length"] == 30
    assert abs(s["mean_phred_quality"] - (40 * 40 + 20 * 20) / 60) < 1e-6
    assert abs(s["gc_content"] - 40 / 60) < 1e-6
    txt = markdown_report({**s, "contigs": 1, "n50": 40, "time_seconds": {"total": 1.0},
                           "peak_memory_MB": 10})
    assert "N50" in txt and "Memoria" in txt


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
