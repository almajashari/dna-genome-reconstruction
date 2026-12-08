"""Synthetic dataset generator.

Creates
  * reference.fasta       - a random reference genome (with optional repeats)
  * sample.fasta          - the "true" genome to reconstruct = reference + mutations
  * truth_mutations.tsv   - SNPs / insertions / deletions applied to the reference
  * reads.fastq           - noisy reads sampled from the sample genome with
                            substitutions, insertions, deletions, reverse-complement
                            orientation, duplicates, uneven coverage and phred qualities.
"""
import os
import numpy as np

from .seqio import write_fasta, write_fastq, decode, revcomp_codes

BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def random_genome(rng, length, repeat_count=0, repeat_len=0, repeat_divergence=0.0):
    g = rng.integers(0, 4, size=length, dtype=np.uint8)
    if repeat_count > 0 and repeat_len > 0 and repeat_count * repeat_len * 2 < length:
        unit = rng.integers(0, 4, size=repeat_len, dtype=np.uint8)
        slots = length // repeat_len
        chosen = rng.choice(slots, size=repeat_count, replace=False)
        for s in chosen:
            copy = unit.copy()
            mut = rng.random(repeat_len) < repeat_divergence
            copy[mut] = (copy[mut] + rng.integers(1, 4, size=mut.sum())) % 4
            g[s * repeat_len:(s + 1) * repeat_len] = copy
    return g


def make_mutations(rng, ref, snp_rate, indel_rate, max_indel=5, min_spacing=25):
    """Return a sorted list of (pos0, type, ref_allele, alt_allele) in reference coords."""
    G = len(ref)
    n_snp = rng.binomial(G, snp_rate)
    n_indel = rng.binomial(G, indel_rate)
    types = ["SNP"] * n_snp + ["INS" if rng.random() < 0.5 else "DEL" for _ in range(n_indel)]
    rng.shuffle(types)
    positions = np.sort(rng.choice(np.arange(50, G - 50), size=len(types), replace=False)) \
        if types else np.zeros(0, int)
    muts, last = [], -10 ** 9
    for p, t in zip(positions, types):
        p = int(p)
        if p - last < min_spacing:
            continue
        r = decode(ref[p:p + 1])
        if t == "SNP":
            alt = "ACGT"[(int(ref[p]) + int(rng.integers(1, 4))) % 4]
            muts.append((p, "SNP", r, alt))
        elif t == "INS":
            L = int(rng.integers(1, max_indel + 1))
            muts.append((p, "INS", "-", decode(rng.integers(0, 4, size=L, dtype=np.uint8))))
        else:
            L = int(rng.integers(1, max_indel + 1))
            muts.append((p, "DEL", decode(ref[p:p + L]), "-"))
            p += L
        last = p
    return muts


def apply_mutations(ref_str, muts):
    out, cur = [], 0
    for p, t, r, a in muts:
        out.append(ref_str[cur:p])
        if t == "SNP":
            out.append(a)
            cur = p + 1
        elif t == "INS":  # inserted before reference base p
            out.append(a)
            cur = p
        else:
            cur = p + len(r)
    out.append(ref_str[cur:])
    return "".join(out)


def _uneven_starts(rng, n, max_start, uneven):
    if not uneven:
        return rng.integers(0, max_start + 1, size=n)
    grid = np.linspace(0, 1, 2000)
    dens = 1.0 + 0.6 * np.sin(2 * np.pi * grid * 3) + 0.3 * np.sin(2 * np.pi * grid * 11)
    cdf = np.cumsum(dens)
    cdf /= cdf[-1]
    u = rng.random(n)
    return (np.interp(u, cdf, grid) * max_start).astype(np.int64)


def noisy_copy(rng, frag, sub_rate, ins_rate, del_rate):
    """Apply sequencing errors; return (codes, phred)."""
    L = len(frag)
    u = rng.random(L)
    is_del = u < del_rate
    is_sub = (u >= del_rate) & (u < del_rate + sub_rate)
    is_ins = rng.random(L) < ins_rate
    seq = frag.copy()
    seq[is_sub] = (seq[is_sub] + rng.integers(1, 4, size=is_sub.sum(), dtype=np.uint8)) % 4
    qual = np.clip(rng.normal(35, 4, size=L), 20, 41).astype(np.uint8)
    qual[is_sub] = rng.integers(3, 16, size=is_sub.sum())
    # lower the quality next to a deletion
    dpos = np.nonzero(is_del)[0]
    qual[np.clip(dpos + 1, 0, L - 1)] = np.minimum(qual[np.clip(dpos + 1, 0, L - 1)], 18)
    keep = ~is_del
    ins_idx = np.nonzero(is_ins & keep)[0]
    if len(ins_idx):
        ins_b = rng.integers(0, 4, size=len(ins_idx), dtype=np.uint8)
        ins_q = rng.integers(3, 16, size=len(ins_idx)).astype(np.uint8)
        seq = np.insert(seq, ins_idx, ins_b)
        qual = np.insert(qual, ins_idx, ins_q)
        keep = np.insert(keep, ins_idx, True)
    return seq[keep], qual[keep]


def simulate(out_dir, genome_length=50_000, coverage=30.0, n_reads=None, read_length=150,
             read_length_sd=15, sub_rate=0.008, ins_rate=0.002, del_rate=0.002,
             snp_rate=0.001, indel_rate=0.0003, repeat_count=4, repeat_len=300,
             repeat_divergence=0.02, revcomp_frac=0.5, dup_frac=0.02, uneven=True, seed=1):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    ref = random_genome(rng, genome_length, repeat_count, repeat_len, repeat_divergence)
    ref_str = decode(ref)
    muts = make_mutations(rng, ref, snp_rate, indel_rate)
    sample_str = apply_mutations(ref_str, muts)
    sample = np.frombuffer(sample_str.encode(), dtype=np.uint8)
    sample = np.searchsorted(BASES, sample).astype(np.uint8)  # back to codes

    if n_reads is None:
        n_reads = int(round(coverage * len(sample) / read_length))
    n_unique = int(round(n_reads * (1 - dup_frac)))
    lens = np.clip(rng.normal(read_length, read_length_sd, size=n_unique),
                   read_length // 2, read_length * 2).astype(np.int64)
    lens = np.minimum(lens, len(sample))
    starts = _uneven_starts(rng, n_unique, len(sample) - read_length, uneven)
    starts = np.minimum(starts, len(sample) - lens)
    records = []
    for i in range(n_unique):
        frag = sample[starts[i]:starts[i] + lens[i]]
        strand = "-" if rng.random() < revcomp_frac else "+"
        if strand == "-":
            frag = revcomp_codes(frag)
        s, q = noisy_copy(rng, frag, sub_rate, ins_rate, del_rate)
        records.append((f"r{i}_pos{starts[i]}_{strand}", decode(s), q))
    for d in range(n_reads - n_unique):  # exact duplicates (e.g. PCR duplicates)
        name, s, q = records[int(rng.integers(0, n_unique))]
        records.append((f"{name}_dup{d}", s, q))
    order = rng.permutation(len(records))
    records = [records[i] for i in order]

    write_fasta(os.path.join(out_dir, "reference.fasta"), [("reference", ref_str)])
    write_fasta(os.path.join(out_dir, "sample.fasta"), [("sample", sample_str)])
    write_fastq(os.path.join(out_dir, "reads.fastq"), records)
    with open(os.path.join(out_dir, "truth_mutations.tsv"), "w") as fh:
        fh.write("pos\ttype\tref\talt\n")
        for p, t, r, a in muts:
            fh.write(f"{p + 1}\t{t}\t{r}\t{a}\n")
    return {
        "genome_length": genome_length, "sample_length": len(sample_str),
        "n_reads": len(records), "n_mutations": len(muts),
        "coverage": sum(len(r[1]) for r in records) / len(sample_str),
    }
