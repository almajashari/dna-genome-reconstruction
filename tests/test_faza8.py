"""Faza 8 tests: seed-chain-extend alignment, normalisation, variant calling."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.align import nw_align  # noqa: E402
from dna.consensus import Pileup  # noqa: E402
from dna.seqio import decode, encode, revcomp_codes  # noqa: E402
from dna.simulate import apply_mutations, make_mutations  # noqa: E402
from dna.variants import (RefIndex, anchor_align, call_variants, compare_truth,  # noqa: E402
                          lis_chain, normalize)
from test_faza7 import noisy_reads  # noqa: E402

rng = np.random.default_rng(8)


def rand_seq(n):
    return "".join(rng.choice(list("ACGT"), n))


def test_lis_chain():
    qp = np.arange(8)
    rp = np.array([10, 20, 5, 30, 40, 7, 50, 60])
    ch = lis_chain(qp, rp)
    assert list(rp[ch]) == [10, 20, 30, 40, 50, 60]


def test_nw_align_reports_multi_base_indel_as_one_gap():
    y = encode("ACGTTTTTGCA")
    x = encode("ACGTTGCA")                 # 3 x T deleted inside a homopolymer
    cost, _, _, ops = nw_align(x, y, False, False)
    runs = np.diff(np.r_[0, (ops == 2).astype(int), 0])
    assert cost == 3 and (runs == 1).sum() == 1


def test_normalize_left_aligns():
    ref = "ACGTTTTTGCA"
    assert normalize(ref, 6, "DEL", "TT", "-")[0] == 3     # leftmost T-run start
    assert normalize("ACAGAGAGT", 8, "INS", "-", "AG") == (2, "INS", "-", "AG")


def test_anchor_align_finds_all_mutations_both_strands():
    ref = encode(rand_seq(20000))
    muts = make_mutations(rng, ref, 0.004, 0.001)
    sample = encode(apply_mutations(decode(ref), muts))
    ri = RefIndex(ref)
    ref_str = decode(ref)
    truth = {normalize(ref_str, *m) for m in muts}
    for q in (sample, revcomp_codes(sample)):
        aln = anchor_align(q, ri)
        got = {normalize(ref_str, r, t, a, b) for r, _, t, a, b in aln["events"]}
        assert got == truth, (len(got), len(truth))
        assert aln["unaligned"] == 0


def test_chimeric_contig_keeps_longest_segment():
    ref = encode(rand_seq(30000))
    chim = np.concatenate([ref[2000:8000], ref[20000:22000]])
    aln = anchor_align(chim, RefIndex(ref))
    assert abs(aln["ref_start"] - 2000) < 5 and abs(aln["ref_end"] - 8000) < 5
    assert aln["events"] == []


def test_call_variants_filters_noise():
    ref = rand_seq(6000)
    muts = make_mutations(rng, encode(ref), 0.004, 0.001)
    sample = apply_mutations(ref, muts)
    reads = noisy_reads(sample, 1200)                       # 30x
    ctg = encode(sample)
    bad = ctg.copy()
    bad[3001] = (bad[3001] + 1) % 4                         # an uncorrected draft error
    pile = Pileup(reads, [bad])
    calls, _ = call_variants([bad], pile, encode(ref))
    truth = [normalize(ref, *m) for m in muts]
    res = compare_truth(calls, truth)
    assert res["recall"] == 1.0 and res["false_positives"] == 0, res
    err = [c for c in calls if c["contig_pos"] == 3001]
    assert len(err) == 1 and err[0]["filter"] == "LowQual" and err[0]["af"] < 0.2


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
