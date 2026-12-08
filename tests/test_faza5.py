"""Faza 5 tests: overlap graph construction and simplification."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.evaluate import true_edges  # noqa: E402
from dna.graph import OverlapGraph  # noqa: E402
from dna.index import indexed_overlaps  # noqa: E402
from dna.naive import all_pairs_overlaps  # noqa: E402
from dna.seqio import ReadSet, read_reads, revcomp, decode  # noqa: E402
from dna.simulate import simulate  # noqa: E402

rng = np.random.default_rng(0)


def test_transitive_edge_is_removed():
    """a -> b -> c and a -> c: the long edge a -> c is implied and removed."""
    g = "".join(rng.choice(list("ACGT"), 400))
    reads = ReadSet(["a", "b", "c"], [g[0:150], g[50:200], g[100:250]])
    ovl, _ = all_pairs_overlaps(reads, 40, 0.0)
    G0 = OverlapGraph(reads, ovl, transitive=False, tips=False)
    G1 = OverlapGraph(reads, ovl)
    assert G0.n_edges() == 3 and G1.n_edges() == 2
    kept = {(int(u) >> 1, int(v) >> 1) for u, v in zip(G1.src[G1.alive], G1.dst[G1.alive])
            if not u & 1}
    assert kept == {(0, 1), (1, 2)}


def test_graph_is_strand_symmetric():
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=8000, coverage=25, seed=5)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        G = OverlapGraph(reads, indexed_overlaps(reads)[0])
        assert (G.alive == G.alive[G.comp]).all()
        assert (G.src[G.comp] == G.dst ^ 1).all() and (G.dst[G.comp] == G.src ^ 1).all()


def test_error_free_genome_becomes_one_chain():
    """No errors, no repeats: after simplification nothing branches and the
    layout spells the genome as one contig."""
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=6000, coverage=25, sub_rate=0, ins_rate=0, del_rate=0,
                 repeat_count=0, dup_frac=0, uneven=False, seed=8)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        G = OverlapGraph(reads, indexed_overlaps(reads, max_error=0.0)[0])
        _, ok = true_edges(G)
        assert ok.all()                               # no false edges
        assert G.stats["branching_nodes"] == 0
        contigs, _ = G.contigs()
        genome = open(os.path.join(d, "sample.fasta")).read().split("\n", 1)[1].replace("\n", "")
        s = decode(contigs[0])
        assert len(contigs) == 1 and (s in genome or revcomp(s) in genome)


def test_simplification_shrinks_graph():
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=10000, coverage=30, seed=9)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        ovl = indexed_overlaps(reads)[0]
        raw = OverlapGraph(reads, ovl, max_degree=0, transitive=False, tips=False)
        full = OverlapGraph(reads, ovl)
        assert full.n_edges() < 0.5 * raw.n_edges()
        assert full.stats["branching_nodes"] < 0.1 * raw.stats["branching_nodes"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
