"""Faza 8: mutation (variant) detection - polished contigs vs. the reference.

After Faza 7 the contigs follow the SAMPLE genome: random sequencing errors
were outvoted, true mutations survived.  The differences between contigs and
the reference genome are therefore the mutations.  A contig is ~10^4 bases
and the reference ~10^5-10^6, so a full DP (O(n*m)) is impossible; we use
SEED-CHAIN-EXTEND:

1. SEED.   k-mers (k=17) that occur exactly ONCE in the reference are indexed
           (sorted hash array).  Each k-mer of the contig that hits one is an
           anchor (contig_pos, ref_pos).  Both strands are tried.
2. CHAIN.  The longest chain of co-linear anchors (increasing in both
           coordinates) is a Longest Increasing Subsequence, O(m log m).
           A diagonal jump > max_jump splits the chain (chimeric contig or a
           repeat copy); the longest co-linear segment is kept.
3. EXTEND. Between consecutive anchors only short gaps remain; they are
           aligned exactly with `nw_align`.  Every difference there is an
           SNP / insertion / deletion event.

Each event is then
* LEFT-NORMALISED - an indel inside a homopolymer / tandem repeat has many
  equivalent positions; shifting it to the left-most one makes calls
  comparable with the truth and with each other;
* FILTERED with the read pileup of Faza 7: PASS if the depth is >= min_depth,
  the fraction of read weight that supports the CONTIG's base (not just the
  most voted base) is >= min_af, the event is not in the poorly covered 30
  bases at a contig end and the contig is placed uniquely (>= 80 % of its
  anchors agree with the chosen placement - not a contig inside a repeat);
  LowQual otherwise.
"""
from bisect import bisect_left

import numpy as np

from .align import nw_align
from .minimizer import INVALID, kmer_hashes
from .seqio import decode, revcomp_codes


class RefIndex:
    """Unique k-mers of the reference: sorted hashes + their positions."""

    def __init__(self, ref_codes, k=17):
        self.ref = ref_codes
        self.k = k
        h = kmer_hashes(ref_codes, k)
        pos = np.arange(len(h))
        valid = h != INVALID
        h, pos = h[valid], pos[valid]
        order = np.argsort(h, kind="stable")
        h, pos = h[order], pos[order]
        _, start, counts = np.unique(h, return_index=True, return_counts=True)
        uniq = start[counts == 1]
        self.h, self.pos = h[uniq], pos[uniq]

    def anchors(self, q):
        qh = kmer_hashes(q, self.k)
        if len(self.h) == 0 or len(qh) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        idx = np.searchsorted(self.h, qh).clip(0, len(self.h) - 1)
        hit = self.h[idx] == qh
        return np.nonzero(hit)[0], self.pos[idx[hit]]


def lis_chain(qp, rp):
    """Indices of the longest chain with increasing rp (qp is already
    increasing): patience sorting, O(m log m)."""
    tails, tails_idx, prev = [], [], [-1] * len(qp)
    for i, r in enumerate(rp.tolist()):
        j = bisect_left(tails, r)
        if j == len(tails):
            tails.append(r)
            tails_idx.append(i)
        else:
            tails[j] = r
            tails_idx[j] = i
        prev[i] = tails_idx[j - 1] if j > 0 else -1
    chain, i = [], tails_idx[-1] if tails_idx else -1
    while i >= 0:
        chain.append(i)
        i = prev[i]
    return chain[::-1]


def _emit(ops, q, r, q0, r0, events):
    """Turn DP ops on q[q0:], r[r0:] into events (ref_pos, query_pos, type,
    ref_allele, alt_allele); return the edit cost."""
    qi, ri, cost, t, n = q0, r0, 0, 0, len(ops)
    while t < n:
        op = ops[t]
        if op == 0:
            if q[qi] != r[ri]:
                events.append((ri, qi, "SNP", "ACGTN"[r[ri]], "ACGTN"[q[qi]]))
                cost += 1
            qi += 1
            ri += 1
            t += 1
        elif op == 1:
            s = qi
            while t < n and ops[t] == 1:
                qi += 1
                t += 1
            events.append((ri, s, "INS", "-", decode(q[s:qi])))
            cost += qi - s
        else:
            s = ri
            while t < n and ops[t] == 2:
                ri += 1
                t += 1
            events.append((s, qi, "DEL", decode(r[s:ri]), "-"))
            cost += ri - s
    return cost


def anchor_align(query, ref_index, max_gap=4000, margin=200, max_jump=200):
    """Seed-chain-extend alignment of a contig against the reference.

    Returns dict(strand, ref_start, ref_end, cost, events, unaligned,
    query_len, anchors) or None.  Ends of the contig that do not fit the
    reference (cost > 25 %) are soft-clipped instead of being reported as
    variants.
    """
    ref, k = ref_index.ref, ref_index.k
    best = None
    for strand in (0, 1):
        q = query if strand == 0 else revcomp_codes(query)
        qp, rp = ref_index.anchors(q)
        if best is None or len(qp) > len(best[1]):
            best = (strand, qp, rp, q)
    strand, qp, rp, q = best
    n_hits = len(qp)
    if len(qp) < 3:
        return None
    chain = lis_chain(qp, rp)
    qp, rp = qp[chain], rp[chain]
    diag = rp - qp
    cuts = np.nonzero(np.abs(np.diff(diag)) > max_jump)[0] + 1
    if len(cuts):                       # keep the longest co-linear segment
        bounds = np.r_[0, cuts, len(qp)]
        s = int(np.argmax(np.diff(bounds)))
        qp, rp = qp[bounds[s]:bounds[s + 1]], rp[bounds[s]:bounds[s + 1]]
        if len(qp) < 3:
            return None
    events, cost, unaligned = [], 0, 0
    Lq, Lr = len(q), len(ref)

    # ---- prefix before the first anchor (free start in the reference)
    q0, r0 = int(qp[0]), int(rp[0])
    ref_start = r0
    if q0 > 0:
        rs = max(0, r0 - q0 - margin)
        if q0 <= max_gap:
            c, ys, _, ops = nw_align(q[:q0], ref[rs:r0], True, False)
            if c > 0.25 * q0 + 3:
                unaligned += q0
            else:
                cost += _emit(ops, q, ref, 0, rs + ys, events)
                ref_start = rs + ys
        else:
            unaligned += q0
    # ---- between anchors
    qc, rc = q0, r0
    for a in range(len(qp)):
        qa, ra = int(qp[a]), int(rp[a])
        if qa < qc or ra < rc:                       # overlaps the previous anchor
            if qa - ra == qc - rc and qa + k > qc:
                qc, rc = qa + k, ra + k
            continue
        gq, gr = qa - qc, ra - rc
        if gq or gr:
            if gq == gr and np.array_equal(q[qc:qa], ref[rc:ra]):
                pass
            elif gq <= max_gap and gr <= max_gap:
                _, _, _, ops = nw_align(q[qc:qa], ref[rc:ra], False, False)
                cost += _emit(ops, q, ref, qc, rc, events)
            else:
                cost += max(gq, gr)
                unaligned += gq
        qc, rc = qa + k, ra + k
    # ---- suffix after the last anchor (free end in the reference)
    tq = Lq - qc
    ref_end = rc
    if tq > 0:
        re_ = min(Lr, rc + tq + margin)
        if tq <= max_gap:
            c, _, ye, ops = nw_align(q[qc:], ref[rc:re_], False, True)
            if c > 0.25 * tq + 3:
                unaligned += tq
            else:
                cost += _emit(ops, q, ref, qc, rc, events)
                ref_end = rc + ye
        else:
            unaligned += tq
    return {"strand": strand, "ref_start": ref_start, "ref_end": ref_end, "cost": cost,
            "events": events, "unaligned": unaligned, "query_len": Lq,
            "anchors": len(qp),
            # share of the anchors that agree with the chosen placement: a
            # contig lying inside a repeat also hits the other copies
            "anchor_fraction": len(qp) / n_hits}


def normalize(ref_str, pos, typ, ref_al, alt_al):
    """Left-align an indel (0-based pos); SNPs are returned unchanged."""
    if typ == "DEL":
        L = len(ref_al)
        while pos > 0 and ref_str[pos - 1] == ref_str[pos + L - 1]:
            pos -= 1
        ref_al = ref_str[pos:pos + L]
    elif typ == "INS":
        while pos > 0 and ref_str[pos - 1] == alt_al[-1]:
            alt_al = alt_al[-1] + alt_al[:-1]
            pos -= 1
    return pos, typ, ref_al, alt_al


def call_variants(contigs, pileup, ref_codes, k=17, min_depth=5, min_af=0.6, edge=30,
                  min_anchor_fraction=0.8):
    """Align every contig to the reference and report filtered differences.

    Returns (calls sorted by position, per-contig alignments)."""
    ref_index = RefIndex(ref_codes, k)
    ref_str = decode(ref_codes)
    calls, alignments = {}, []
    for c, ctg in enumerate(contigs):
        aln = anchor_align(ctg, ref_index)
        alignments.append(aln)
        if aln is None:
            continue
        L = len(ctg)
        # a contig inside a repeat may be placed on the wrong copy: then the
        # divergence between the copies would look like mutations
        unique_place = aln["anchor_fraction"] >= min_anchor_fraction
        for rpos, qpos, typ, ra, aa in aln["events"]:
            # contig coordinate in the ORIGINAL orientation (the pileup's)
            cpos = qpos if aln["strand"] == 0 else L - 1 - qpos
            cpos = min(max(cpos, 0), L - 1)
            if typ == "SNP":
                depth, af = pileup.site_support(c, cpos)
            else:                       # indel: weakest support around the event
                win = range(max(0, cpos - 2), min(L, cpos + 3))
                sup = [pileup.site_support(c, p) for p in win]
                depth = min(s[0] for s in sup)
                # reads that disagree either vote another base / "deletion" at
                # these positions or insert bases between them
                af = min(s[1] for s in sup) - max(pileup.insertion_fraction(c, p) for p in win)
            at_edge = min(qpos, L - qpos) < edge
            pos, typ, ra, aa = normalize(ref_str, rpos, typ, ra, aa)
            flt = "PASS" if (depth >= min_depth and af >= min_af and not at_edge
                             and unique_place) else "LowQual"
            key = (pos, typ, ra, aa)
            old = calls.get(key)
            # the same variant may be seen by two overlapping contigs: keep the best
            if old is None or (old["filter"] != "PASS" and flt == "PASS") or \
                    (old["filter"] == flt and old["depth"] < depth):
                calls[key] = {"pos": pos, "type": typ, "ref": ra, "alt": aa, "contig": c,
                              "contig_pos": cpos, "depth": int(depth), "af": float(af),
                              "filter": flt}
    return sorted(calls.values(), key=lambda v: v["pos"]), alignments


def write_vcf(path, calls, ref_str, chrom="reference"):
    """Minimal VCF 4.2 (1-based; indels carry the preceding reference base)."""
    with open(path, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write('##FILTER=<ID=LowQual,Description="low depth, low allele fraction or contig end">\n')
        fh.write('##INFO=<ID=DP,Number=1,Type=Integer,Description="read depth">\n')
        fh.write('##INFO=<ID=AF,Number=1,Type=Float,Description="read weight supporting ALT">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for v in calls:
            p = v["pos"]
            if v["type"] == "SNP":
                pos, r, a = p + 1, v["ref"], v["alt"]
            else:
                anchor = ref_str[p - 1] if p > 0 else "N"
                pos = p                                  # 1-based position of the anchor
                r = anchor + (v["ref"] if v["type"] == "DEL" else "")
                a = anchor + (v["alt"] if v["type"] == "INS" else "")
            fh.write(f"{chrom}\t{pos}\t.\t{r}\t{a}\t.\t{v['filter']}\t"
                     f"DP={v['depth']};AF={v['af']:.2f}\n")


# ------------------------------------------------------------------ evaluation
def load_truth(path, ref_str):
    out = []
    with open(path) as fh:
        next(fh)
        for line in fh:
            p, t, r, a = line.rstrip("\n").split("\t")
            out.append(normalize(ref_str, int(p) - 1, t, r, a))
    return out


def covered_by_contigs(truth, alignments, margin=30):
    """Mask of true mutations that lie inside the reference span of some
    contig alignment (away from its ends): only those can be detected."""
    spans = [(a["ref_start"] + margin, a["ref_end"] - margin) for a in alignments if a]
    return np.array([any(s <= p < e for s, e in spans) for p, *_ in truth], dtype=bool)


def compare_truth(calls, truth, tol=5, only_pass=True):
    """Match calls with the truth: same type, |pos diff| <= tol, same ALT
    for SNPs and same length for indels."""
    passed = [c for c in calls if c["filter"] == "PASS" or not only_pass]
    used = [False] * len(passed)
    by_type = {}
    for i, c in enumerate(passed):
        by_type.setdefault(c["type"], []).append(i)
    tp, tp_type = 0, {"SNP": 0, "INS": 0, "DEL": 0}
    for p, t, r, a in truth:
        for i in by_type.get(t, []):
            c = passed[i]
            if used[i] or abs(c["pos"] - p) > tol:
                continue
            same = (c["alt"] == a) if t == "SNP" else \
                (len(c["alt"] if t == "INS" else c["ref"]) == len(a if t == "INS" else r))
            if same:
                used[i] = True
                tp += 1
                tp_type[t] += 1
                break
    fp = len(passed) - tp
    fn = len(truth) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n_type = {t: sum(1 for x in truth if x[1] == t) for t in tp_type}
    return {"true_mutations": len(truth), "called": len(passed), "true_positives": tp,
            "false_positives": fp, "false_negatives": fn, "precision": prec, "recall": rec,
            "f1": f1, "recall_by_type": {t: (tp_type[t] / n_type[t] if n_type[t] else None)
                                         for t in tp_type},
            "fp_calls": [c for i, c in enumerate(passed) if not used[i]]}
