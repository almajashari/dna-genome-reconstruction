"""Faza 1 tests: encoding, I/O and the data generator.

Run:  .venv/bin/python -m pytest tests   (or  .venv/bin/python tests/test_faza1.py)
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.seqio import (encode, decode, revcomp, read_reads, read_fasta,  # noqa: E402
                       write_fastq)
from dna.simulate import simulate, apply_mutations  # noqa: E402


def _origin(name):
    """Simulated read names look like r12_pos3456_+ (optionally _dupN)."""
    parts = name.split("_")
    return int(parts[1][3:]), parts[2]


def test_encoding_roundtrip():
    s = "ACGTTGCAN"
    assert decode(encode(s)) == s
    assert revcomp("AACGTN") == "NACGTT"
    assert revcomp(revcomp(s)) == s


def test_apply_mutations():
    ref = "AAAACCCCGGGG"
    muts = [(1, "SNP", "A", "T"), (4, "INS", "-", "TT"), (8, "DEL", "GG", "-")]
    assert apply_mutations(ref, muts) == "ATAA" + "TT" + "CCCC" + "GG"


def test_fastq_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.fastq")
        write_fastq(p, [("a", "ACGT", [30, 31, 2, 40]), ("b", "GG", [10, 20])])
        r = read_reads(p)
        assert r.names == ["a", "b"] and r.get_seq(0) == "ACGT" and r.get_seq(1, 1) == "CC"
        assert list(r.quals) == [30, 31, 2, 40, 10, 20]


def test_error_free_reads_come_from_the_genome():
    """Without sequencing errors every read must be an exact substring of the
    sample genome at the recorded position (reverse-complemented if '-')."""
    with tempfile.TemporaryDirectory() as d:
        simulate(d, genome_length=5000, coverage=10, sub_rate=0, ins_rate=0, del_rate=0,
                 dup_frac=0, seed=4)
        genome = read_fasta(os.path.join(d, "sample.fasta"))[0][1]
        reads = read_reads(os.path.join(d, "reads.fastq"))
        for i, name in enumerate(reads.names):
            pos, strand = _origin(name)
            seq = reads.get_seq(i)
            frag = genome[pos:pos + len(seq)]
            assert seq == (frag if strand == "+" else revcomp(frag)), name


def test_noise_properties():
    with tempfile.TemporaryDirectory() as d:
        info = simulate(d, genome_length=20000, coverage=30, dup_frac=0.05, seed=5)
        reads = read_reads(os.path.join(d, "reads.fastq"))
        names = reads.names
        rc = np.mean([_origin(n)[1] == "-" for n in names])
        dups = sum("_dup" in n for n in names)
        assert 0.45 < rc < 0.55                       # ~half reverse-complemented
        assert abs(dups - 0.05 * len(names)) < 0.01 * len(names)
        assert 25 < info["coverage"] < 35
        assert info["n_mutations"] > 0
        # low-quality bases are the ones the simulator corrupted
        assert (reads.quals < 20).mean() < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
