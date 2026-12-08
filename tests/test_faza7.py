"""Faza 7 tests: semi-global banded alignment and consensus polishing."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dna.align import semiglobal_banded  # noqa: E402
from dna.consensus import Pileup, polish  # noqa: E402
from dna.evaluate import edit_distance  # noqa: E402
from dna.seqio import ReadSet, decode, encode, revcomp  # noqa: E402
from dna.simulate import noisy_copy  # noqa: E402

rng = np.random.default_rng(3)


def rand_seq(n):
    return "".join(rng.choice(list("ACGT"), n))


def test_semiglobal_banded_traceback():
    y = rand_seq(400)
    x = y[100:150] + "A" + y[150:200] + y[201:250]          # 1 insertion + 1 deletion
    cost, ys, ops = semiglobal_banded(encode(x), encode(y), 100, 10)
    assert cost == edit_distance(x, y[100:250]) == 2 and ys == 100
    assert (ops == 1).sum() == 1 and (ops == 2).sum() == 1
    # the operations rebuild both sequences
    assert (ops != 2).sum() == len(x) and (ops != 1).sum() == 150


def noisy_reads(genome, n, L=150, err=(0.02, 0.005, 0.005)):
    names, seqs, quals = [], [], []
    G = encode(genome)
    for i in range(n):
        s = int(rng.integers(0, len(genome) - L))
        c, q = noisy_copy(rng, G[s:s + L], *err)
        seq = decode(c)
        if rng.random() < 0.5:
            seq, q = revcomp(seq), q[::-1]
        names.append(f"r{i}_pos{s}")
        seqs.append(seq)
        quals.append("".join(chr(int(v) + 33) for v in q))
    return ReadSet(names, seqs, quals)


def test_polish_removes_draft_errors():
    genome = rand_seq(3000)
    reads = noisy_reads(genome, 600)                         # 30x, ~3% errors
    draft = list(genome)
    for p in rng.choice(np.arange(50, 2950), 60, replace=False):   # 2% errors in the draft
        r = rng.random()
        if r < 0.6:
            draft[p] = "ACGT"[("ACGT".index(draft[p]) + 1) % 4]
        elif r < 0.8:
            draft[p] = ""
        else:
            draft[p] += "T"
    draft = "".join(draft)
    before = edit_distance(draft, genome)
    out, log = polish(reads, [encode(draft)], rounds=2)
    after = edit_distance(decode(out[0]), genome)
    assert before >= 55 and after <= 2, (before, after)
    assert log[0]["mapped_fraction"] > 0.95
    assert log[1]["substitutions"] + log[1]["inserted_bases"] + log[1]["deleted_bases"] <= 2


def test_quality_weighting_helps_at_low_coverage():
    genome = rand_seq(3000)
    reads = noisy_reads(genome, 100, err=(0.06, 0.0, 0.0))    # 5x, many substitutions
    g = encode(genome)
    res = {}
    for uq in (True, False):
        out, _ = polish(reads, [g.copy()], rounds=1, use_quality=uq)
        res[uq] = edit_distance(decode(out[0]), genome)
    assert res[True] < res[False], res


def test_no_false_tail_on_contig_ends():
    genome = rand_seq(4000)
    reads = noisy_reads(genome, 800)
    ctg = encode(genome[1000:3000])                        # reads run past both ends
    out, log = polish(reads, [ctg], rounds=3)
    assert len(out[0]) == 2000 and edit_distance(decode(out[0]), genome[1000:3000]) <= 1
    assert log[-1]["inserted_bases"] == 0


def test_pileup_maps_both_strands():
    genome = rand_seq(2000)
    reads = noisy_reads(genome, 300)
    pile = Pileup(reads, [encode(genome)])
    assert pile.n_mapped >= 295
    assert 0.3 < pile.read_strand[pile.read_contig >= 0].mean() < 0.7


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
