"""Faza 7: error correction by read mapping and quality-weighted consensus.

The draft contigs from the layout (Faza 6) are read sequences stitched end to
end, so they still carry the sequencing errors of those reads (~1.2 %).
Every base of the genome is, however, covered by ~30 reads whose errors are
independent.  Majority voting over all of them removes the errors:

1. MAPPING.  The contigs get their own minimizer index (Faza 3).  Each read
   (both orientations, contained reads included) looks up its minimizers; the
   densest diagonal cluster gives contig, strand and approximate offset.
2. ALIGNMENT.  The read is aligned inside a window of the contig with
   `semiglobal_banded` (Faza 4 band + traceback), O(L * b) per read.
3. PILEUP.  Each aligned base votes for (A, C, G, T, deletion) at its contig
   position with weight P(correct) = 1 - 10^(-Q/10) from its phred quality
   (or weight 1 when quality weighting is off).  Inserted bases are recorded
   as insertion events (position, sequence, weight).
4. CONSENSUS.  Each position takes the heaviest vote; an insertion is added if
   its total weight is more than half of the coverage around it.

After one round the contig changes slightly, so reads are re-mapped and the
vote repeated (`rounds`).  Random errors are outvoted, while true
differences of the sample (supported by most reads) survive.
"""
from collections import defaultdict

import numpy as np

from .align import rc_nb, semiglobal_banded
from .jit import njit
from .minimizer import all_minimizers, minimizers
from .seqio import decode, encode

DIAG_OFF = 1 << 30


def quality_weights(use_quality=True):
    if not use_quality:
        return np.ones(94, dtype=np.float32)
    qw = (1.0 - 10.0 ** (-np.arange(94) / 10.0)).astype(np.float32)
    qw[0] = 0.05
    return qw


@njit
def _rev_u8(a):
    L = a.shape[0]
    out = np.empty(L, dtype=np.uint8)
    for i in range(L):
        out[i] = a[L - 1 - i]
    return out


@njit
def map_reads(codes, quals, offsets, ctg_codes, ctg_off, cH, cC, cP, k, w, bw_min, err,
              min_identity, min_hits, max_occ, qw, counts, depth,
              ins_pos, ins_len, ins_w, ins_start, ins_bases):
    """Map every read to the contigs and accumulate the weighted pileup.

    Returns per-read (contig, strand, start, identity), the number of
    insertion events written to the ins_* buffers and the DP cells used.
    """
    n = offsets.shape[0] - 1
    r_ctg = np.full(n, -1, dtype=np.int32)
    r_str = np.zeros(n, dtype=np.int8)
    r_pos = np.zeros(n, dtype=np.int32)
    r_id = np.zeros(n, dtype=np.float32)
    n_ins = 0
    n_ib = 0
    cells = 0
    for i in range(n):
        fwd = codes[offsets[i]:offsets[i + 1]]
        L = fwd.shape[0]
        tol = bw_min + int(err * L)
        best_c = 0
        best_ctg = -1
        best_d = 0
        best_s = 0
        for strand in range(2):
            q = fwd if strand == 0 else rc_nb(fwd)
            hh, pp = minimizers(q, k, w)
            lo_idx = np.searchsorted(cH, hh, side="left")
            hi_idx = np.searchsorted(cH, hh, side="right")
            tot = 0
            for t in range(hh.shape[0]):
                if hi_idx[t] - lo_idx[t] <= max_occ:
                    tot += hi_idx[t] - lo_idx[t]
            keys = np.empty(tot, dtype=np.int64)
            nk = 0
            for t in range(hh.shape[0]):
                if hi_idx[t] - lo_idx[t] > max_occ:
                    continue
                for e in range(lo_idx[t], hi_idx[t]):
                    keys[nk] = (np.int64(cC[e]) << np.int64(31)) | \
                        np.int64(cP[e] - pp[t] + DIAG_OFF)
                    nk += 1
            keys = np.sort(keys[:nk])
            a = 0
            while a < nk:                       # densest diagonal window per contig
                c = keys[a] >> 31
                b = a
                while b < nk and (keys[b] >> 31) == c:
                    b += 1
                lo = a
                for hi in range(a, b):
                    dh = (keys[hi] & 0x7FFFFFFF) - DIAG_OFF
                    while dh - ((keys[lo] & 0x7FFFFFFF) - DIAG_OFF) > tol:
                        lo += 1
                    if hi - lo + 1 > best_c:
                        best_c = hi - lo + 1
                        best_ctg = c
                        best_d = (keys[(lo + hi) // 2] & 0x7FFFFFFF) - DIAG_OFF
                        best_s = strand
                a = b
        if best_c < min_hits:
            continue
        q = fwd if best_s == 0 else rc_nb(fwd)
        qq = quals[offsets[i]:offsets[i + 1]]
        if best_s == 1:
            qq = _rev_u8(qq)
        cs = ctg_off[best_ctg]
        Lc = ctg_off[best_ctg + 1] - cs
        ws = max(0, best_d - tol)
        we = min(Lc, best_d + L + tol)
        if we - ws < L // 2:
            continue
        y = ctg_codes[cs + ws:cs + we]
        cost, ys, ops = semiglobal_banded(q, y, best_d - ws, tol)
        cells += L * (2 * tol + 1)
        ident = 1.0 - cost / L
        if ident < min_identity:
            continue
        r_ctg[i] = best_ctg
        r_str[i] = best_s
        r_pos[i] = ws + ys
        r_id[i] = ident
        # ---- pileup ----
        g = cs + ws + ys
        ri = 0
        t = 0
        nops = ops.shape[0]
        while t < nops:
            op = ops[t]
            if op == 0:                        # base vs base
                base = q[ri]
                if base < 4:
                    counts[g, base] += qw[qq[ri]]
                depth[g] += 1
                g += 1
                ri += 1
                t += 1
            elif op == 2:                      # read skips a contig base: vote "deletion"
                qv = qq[ri] if ri < L else qq[L - 1]
                if ri > 0 and qq[ri - 1] < qv:
                    qv = qq[ri - 1]
                counts[g, 4] += qw[qv]
                depth[g] += 1
                g += 1
                t += 1
            else:                              # run of inserted read bases
                st = ri
                wsum = 0.0
                while t < nops and ops[t] == 1:
                    wsum += qw[qq[ri]]
                    ri += 1
                    t += 1
                pos = g - cs
                if 0 < pos < Lc and ri - st <= 50:
                    ins_pos[n_ins] = g
                    ins_len[n_ins] = ri - st
                    ins_w[n_ins] = wsum / (ri - st)
                    ins_start[n_ins] = n_ib
                    for u in range(st, ri):
                        ins_bases[n_ib] = q[u]
                        n_ib += 1
                    n_ins += 1
    return r_ctg, r_str, r_pos, r_id, n_ins, cells


class Pileup:
    """All reads mapped onto a set of contigs, with per-position votes."""

    def __init__(self, reads, contigs, k=15, w=5, err=0.08, min_identity=0.8, bw_min=8,
                 use_quality=True):
        self.contigs = contigs
        ctg_off = np.zeros(len(contigs) + 1, dtype=np.int64)
        np.cumsum([len(c) for c in contigs], out=ctg_off[1:])
        self.ctg_off = ctg_off
        ctg_codes = np.concatenate(contigs) if contigs else np.zeros(0, np.uint8)
        H, C, P = all_minimizers(ctg_codes, ctg_off, k, w)
        order = np.argsort(H, kind="stable")
        H, C, P = H[order], C[order], P[order]
        # repeat masking as in Faza 3: skip minimizers that occur too often
        _, occ = np.unique(H, return_counts=True)
        max_occ = max(10, 4 * int(np.median(occ))) if len(occ) else 10
        total = len(ctg_codes)
        self.counts = np.zeros((total, 5), dtype=np.float32)
        self.depth = np.zeros(total, dtype=np.int32)
        nb = len(reads.codes)
        ins_pos = np.zeros(nb, dtype=np.int64)
        ins_len = np.zeros(nb, dtype=np.int32)
        ins_w = np.zeros(nb, dtype=np.float32)
        ins_start = np.zeros(nb, dtype=np.int64)
        ins_bases = np.zeros(nb, dtype=np.uint8)
        r_ctg, r_str, r_pos, r_id, n_ins, cells = map_reads(
            reads.codes, reads.quals, reads.offsets, ctg_codes, ctg_off, H, C, P,
            k, w, bw_min, err, min_identity, 2, max_occ, quality_weights(use_quality),
            self.counts, self.depth, ins_pos, ins_len, ins_w, ins_start, ins_bases)
        self.read_contig, self.read_strand, self.read_pos, self.read_identity = \
            r_ctg, r_str, r_pos, r_id
        self.dp_cells = int(cells)
        self.insertions = defaultdict(lambda: defaultdict(float))
        for t in range(n_ins):
            s = ins_start[t]
            self.insertions[int(ins_pos[t])][decode(ins_bases[s:s + ins_len[t]])] += \
                float(ins_w[t])

    @property
    def n_mapped(self):
        return int((self.read_contig >= 0).sum())

    def consensus(self, edge=20):
        """Corrected contigs and counts of the changes (substitutions,
        deleted and inserted bases) made to the drafts.

        Insertions closer than `edge` bases to a contig end are ignored: there
        the reads that run past the end of the contig are forced to align
        their overhang as an "insertion", which would make the contig grow a
        false tail on every round."""
        out = []
        ch = {"substitutions": 0, "deleted_bases": 0, "inserted_bases": 0}
        for c, draft in enumerate(self.contigs):
            s, e = self.ctg_off[c], self.ctg_off[c + 1]
            cnt = self.counts[s:e]
            tot = cnt.sum(axis=1)
            call = cnt.argmax(axis=1).astype(np.uint8)
            call[tot == 0] = draft[tot == 0]          # no coverage: keep the draft
            ch["substitutions"] += int(((call < 4) & (call != draft)).sum())
            ch["deleted_bases"] += int((call == 4).sum())
            pieces, last = [], 0
            for p in sorted(p - s for p in self.insertions if s + edge <= p <= e - edge):
                evs = self.insertions[p + s]
                ref_w = 0.5 * (tot[p - 1] + tot[p])
                if sum(evs.values()) > 0.5 * ref_w:
                    seq = max(evs.items(), key=lambda kv: kv[1])[0]
                    pieces += [call[last:p], encode(seq)]
                    ch["inserted_bases"] += len(seq)
                    last = p
            pieces.append(call[last:])
            seq = np.concatenate(pieces)
            out.append(seq[seq != 4])                 # 4 = "deletion" won the vote
        return out, ch

    def site_support(self, contig, pos, base=None):
        """(depth, fraction of the read weight that supports `base`) at a
        contig position; without `base` the contig's own base is used.
        A contig base that the reads do not confirm has a small fraction."""
        g = self.ctg_off[contig] + pos
        tot = float(self.counts[g].sum())
        if base is None:
            base = int(self.contigs[contig][pos])
        return int(self.depth[g]), (float(self.counts[g, base]) / tot if tot > 0 else 0.0)

    def insertion_fraction(self, contig, pos):
        """Fraction of the read weight that inserts bases right before `pos`."""
        g = self.ctg_off[contig] + pos
        tot = float(self.counts[g].sum())
        w = sum(self.insertions[g].values()) if g in self.insertions else 0.0
        return w / tot if tot > 0 else 0.0


def polish(reads, contigs, rounds=2, k=15, w=5, err=0.08, min_identity=0.8,
           use_quality=True, edge=20, callback=None):
    """Iterated map -> vote -> consensus.  Returns (contigs, per-round stats)."""
    import time
    log = []
    for r in range(rounds):
        t0 = time.perf_counter()
        pile = Pileup(reads, contigs, k, w, err, min_identity, use_quality=use_quality)
        contigs, ch = pile.consensus(edge)
        row = {"round": r + 1, "mapped_reads": pile.n_mapped,
               "mapped_fraction": pile.n_mapped / max(len(reads), 1),
               "mean_mapping_identity": float(pile.read_identity[pile.read_contig >= 0].mean())
               if pile.n_mapped else 0.0,
               "dp_cells": pile.dp_cells, **ch,
               "seconds": round(time.perf_counter() - t0, 3)}
        if callback:
            row.update(callback(contigs))
        log.append(row)
    return contigs, log


def ambiguous_sites(pile, min_depth=8, min_af=0.25):
    """Positions where a SECOND allele carries >= min_af of the read weight:
    possible heterozygous variants or two collapsed repeat copies.
    Returns rows (contig, pos, allele1, allele2, depth, second_fraction)."""
    rows = []
    for c in range(len(pile.contigs)):
        s, e = pile.ctg_off[c], pile.ctg_off[c + 1]
        cnt = pile.counts[s:e]
        tot = cnt.sum(axis=1)
        second = np.sort(cnt, axis=1)[:, -2]
        frac = np.divide(second, tot, out=np.zeros_like(tot), where=tot > 0)
        hits = np.nonzero((pile.depth[s:e] >= min_depth) & (frac >= min_af))[0]
        order = np.argsort(-cnt, axis=1)
        for p in hits:
            rows.append((c, int(p), "ACGT-"[order[p, 0]], "ACGT-"[order[p, 1]],
                         int(pile.depth[s + p]), float(frac[p])))
    return rows
