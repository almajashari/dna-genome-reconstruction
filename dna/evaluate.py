"""Evaluation helpers.

Faza 2: per-contig accuracy with Myers' bit-parallel approximate string
matching.  For a contig P (length m) and genome T (length n) it computes the
smallest edit distance between P and ANY substring of T in
O(n * ceil(m / w)) word operations - here Python big integers are used as
m-bit vectors, which is fast enough for contigs up to ~10^5 bases.
"""
from .seqio import decode, revcomp


def _peq(p):
    peq = {}
    for i, c in enumerate(p):
        peq[c] = peq.get(c, 0) | (1 << i)
    return peq


def myers(pattern, text, search=True):
    """Edit distance of `pattern` vs `text` (search=False) or vs the best
    substring of `text` (search=True).  Returns (distance, end position)."""
    m = len(pattern)
    if m == 0:
        return (0 if search else len(text)), 0
    peq = _peq(pattern)
    full, high = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = full, 0, m
    best, best_end = m, 0
    for j, c in enumerate(text):
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & full)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = (ph << 1) & full if search else ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = mh | (~(xv | ph) & full)
        mv = ph & xv
        if search and score < best:
            best, best_end = score, j + 1
    return (best, best_end) if search else (score, len(text))


def edit_distance(a, b):
    """Exact global (Levenshtein) edit distance."""
    if len(a) < len(b):
        a, b = b, a
    return myers(b, a, search=False)[0]


def n50(lengths):
    s = sorted(lengths, reverse=True)
    half, acc = sum(s) / 2, 0
    for L in s:
        acc += L
        if acc >= half:
            return L
    return 0


def contig_accuracy(contigs, genome, min_len=0):
    """Best placement of every contig (either strand) in the genome.

    Returns a list of dicts (length, strand, edits, identity, end)."""
    res = []
    for c in contigs:
        if len(c) < min_len:
            continue
        s = decode(c)
        d_f, e_f = myers(s, genome)
        d_r, e_r = myers(revcomp(s), genome)
        d, strand, end = (d_f, "+", e_f) if d_f <= d_r else (d_r, "-", e_r)
        res.append({"length": len(s), "strand": strand, "edits": d,
                    "identity": 1 - d / len(s), "end": end})
    return res


def summarize(contigs, genome, max_exact=150_000):
    lens = [len(c) for c in contigs]
    # Myers search is O(contig * genome / w): skip the identity for big genomes
    acc = contig_accuracy(contigs, genome) if len(genome) <= max_exact else None
    tot = sum(lens)
    out = {
        "contigs": len(contigs),
        "total_length": tot,
        "genome_length": len(genome),
        "longest_contig": max(lens) if lens else 0,
        "n50": n50(lens),
        "contig_identity": (1 - sum(a["edits"] for a in acc) / max(tot, 1)) if acc else None,
        "misassembled_contigs": sum(a["identity"] < 0.9 for a in acc) if acc else None,
    }
    out["misjoins"], out["chimeric_contigs"], out["n50_corrected"] = count_misjoins(contigs, genome)
    return out


def true_overlap_keys(reads, min_overlap=40):
    """Ground-truth overlapping pairs of SIMULATED reads (the read names carry
    the start position in the genome).  Used only for evaluation.

    Returns sorted int64 keys a * n + b (a < b) of pairs whose genome
    intervals overlap by at least `min_overlap` bases."""
    import numpy as np
    n = len(reads)
    start = np.array([int(nm.split("_")[1][3:]) for nm in reads.names], dtype=np.int64)
    end = start + reads.lengths()
    order = np.argsort(start, kind="stable")
    s, e = start[order], end[order]
    # partners of i (in sorted order) are i+1 .. hi[i]-1 with s[j] <= e[i] - min_overlap
    hi = np.searchsorted(s, e - min_overlap, side="right")
    cnt = np.maximum(hi - np.arange(n) - 1, 0)
    I = np.repeat(np.arange(n), cnt)
    J = I + 1 + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    ovl = np.minimum(e[I], e[J]) - s[J]
    keep = ovl >= min_overlap
    a, b = order[I[keep]], order[J[keep]]
    return np.unique(np.minimum(a, b) * n + np.maximum(a, b))


def pair_recall(true_keys, a, b, n):
    """Fraction of true overlapping pairs present among the pairs (a, b)."""
    import numpy as np
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    keys = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    return float(np.isin(true_keys, keys).mean()) if len(true_keys) else 1.0


def true_edges(graph, min_true_overlap=20):
    """SIMULATED data only: is each alive edge of an OverlapGraph a real overlap?

    A node 2r reads the genome forwards if read r was sampled from the '+'
    strand (2r+1 if from '-').  Edge u->v is true when u and v read the genome
    in the same direction, v starts after u in that direction, and their true
    genome intervals overlap.  False edges come from repeats or errors.
    Returns (edge indices, boolean array)."""
    import numpy as np
    names = graph.reads.names
    start = np.array([int(nm.split("_")[1][3:]) for nm in names], dtype=np.int64)
    plus = np.array([nm.split("_")[2][0] == "+" for nm in names])
    end = start + graph.lens
    e = np.nonzero(graph.alive)[0]
    u, v = graph.src[e], graph.dst[e]
    fu = plus[u >> 1] ^ (u & 1).astype(bool)          # node reads genome forwards?
    fv = plus[v >> 1] ^ (v & 1).astype(bool)
    ru, rv = u >> 1, v >> 1
    ovl = np.minimum(end[ru], end[rv]) - np.maximum(start[ru], start[rv])
    order_ok = np.where(fu, start[rv] >= start[ru], end[rv] <= end[ru])
    return e, (fu == fv) & order_ok & (ovl >= min_true_overlap)


class GenomeAnchors:
    """Unique k-mers of the true genome -> position (sorted arrays).
    Used to place contig pieces quickly, without an O(n*m) alignment."""

    def __init__(self, genome_codes, k=21):
        import numpy as np
        from .minimizer import kmer_hashes, INVALID
        self.k = k
        h = kmer_hashes(genome_codes, k)
        pos = np.arange(len(h))
        ok = h != INVALID
        h, pos = h[ok], pos[ok]
        o = np.argsort(h, kind="stable")
        h, pos = h[o], pos[o]
        _, first, cnt = np.unique(h, return_index=True, return_counts=True)
        self.h, self.pos = h[first[cnt == 1]], pos[first[cnt == 1]]

    def anchors(self, q):
        """(query positions, genome positions) of unique k-mers of q."""
        import numpy as np
        from .minimizer import kmer_hashes
        qh = kmer_hashes(q, self.k)
        if not len(self.h) or not len(qh):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        i = np.searchsorted(self.h, qh).clip(0, len(self.h) - 1)
        hit = self.h[i] == qh
        return np.nonzero(hit)[0], self.pos[i[hit]]


def misjoins(contig, ga, max_jump=200, min_support=10):
    """Positions (on the contig) of chimeric junctions.

    Every unique k-mer of the contig is placed on the genome (forward or
    reverse strand).  Along a correct contig the placement moves smoothly; a
    jump of the diagonal by more than `max_jump`, or a strand switch, that is
    supported by >= min_support anchors on both sides is a misjoin."""
    import numpy as np
    from .seqio import revcomp_codes
    qf, rf = ga.anchors(contig)
    qr, rr = ga.anchors(revcomp_codes(contig))
    L = len(contig)
    q = np.concatenate([qf, L - ga.k - qr])                 # positions on the contig
    key = np.concatenate([rf - qf, rr + (L - ga.k - qr) + 10 ** 9])   # strand-separated diagonal
    if len(q) < 2 * min_support:
        return []
    o = np.argsort(q, kind="stable")
    q, key = q[o], key[o]
    cuts = np.nonzero(np.abs(np.diff(key)) > max_jump)[0] + 1
    bounds = np.r_[0, cuts, len(key)]
    sizes = np.diff(bounds)
    segs = [bounds[i] for i in range(len(sizes)) if sizes[i] >= min_support]
    seg_end = {bounds[i]: bounds[i + 1] for i in range(len(sizes))}
    out = []
    for a, b in zip(segs, segs[1:]):
        if abs(np.median(key[a:a + min_support]) - np.median(key[b:b + min_support])) > max_jump:
            out.append(int((q[seg_end[a] - 1] + q[b]) // 2))
    return out


def count_misjoins(contigs, genome_str):
    """(misjoins, chimeric contigs, corrected N50).  The corrected N50 is the N50
    after cutting every contig at its misjoins (like NGA50 in QUAST): long but
    wrong contigs are not rewarded."""
    from .seqio import encode
    ga = GenomeAnchors(encode(genome_str))
    total, chimeric, pieces = 0, 0, []
    for c in contigs:
        br = misjoins(c, ga)
        total += len(br)
        chimeric += bool(br)
        edges = [0] + br + [len(c)]
        pieces += [b - a for a, b in zip(edges, edges[1:])]
    return total, chimeric, n50(pieces)
