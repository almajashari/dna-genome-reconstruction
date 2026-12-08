"""Minimizer inverted index and candidate-pair generation.

Avoiding the O(n^2) all-pairs comparison
----------------------------------------
1. Every read contributes its (w,k)-minimizers (forward strand) to an inverted
   index stored as three parallel numpy arrays sorted by hash
   (hash -> read id, position).  Lookup is a binary search, O(log N).
2. Very frequent minimizers (repeats, low-complexity DNA) are masked: a hash
   occurring more than `max_occ` times carries little information and would
   create a quadratic number of hits.
3. Each read (and its reverse complement) is used as a query.  Every hit
   (j, pos_j) votes for the *diagonal* d = pos_query - pos_j, i.e. where read j
   would start relative to the query.  Hits on (almost) the same diagonal are
   clustered; a pair becomes a candidate only if at least `min_shared`
   minimizers agree and the implied overlap is long enough.
4. Candidates are split into three classes from the query's point of view:
   reads extending it to the right, reads extending it to the left, and
   containments.  Each class keeps its `max_cand` best (most shared
   minimizers).  Without the split, contained reads, which share the most
   minimizers, would take every slot and the reads that actually continue the
   sequence would be lost.  Alignments: O(n * max_cand) instead of O(n^2).
"""
import numpy as np

from .jit import njit
from .minimizer import all_minimizers, minimizers
from .align import rc_nb, overlap_dp, overlap_banded
from .overlap import classify

DIAG_OFF = 1 << 30


class MinimizerIndex:
    def __init__(self, reads, k=15, w=5, max_occ=None):
        self.k, self.w = k, w
        H, R, P = all_minimizers(reads.codes, reads.offsets, k, w)
        order = np.argsort(H, kind="stable")
        H, R, P = H[order], R[order], P[order]
        uniq, start, counts = np.unique(H, return_index=True, return_counts=True)
        # Typical multiplicity ~ coverage/3 (one strand); repeats are far above it.
        multi = counts[counts > 1]
        med = float(np.median(multi)) if len(multi) else 1.0
        self.median_occ = med
        if max_occ is None:
            max_occ = int(max(10, 4 * med))
        self.max_occ = max_occ
        per_entry = np.repeat(counts, counts)
        keep = per_entry <= max_occ
        self.n_total = int(len(H))
        self.n_masked = int((~keep).sum())
        self.H, self.R, self.P = H[keep], R[keep], P[keep]
        self.n_distinct = int(len(uniq))

    def nbytes(self):
        return self.H.nbytes + self.R.nbytes + self.P.nbytes


@njit
def _best_cluster(keys, a, b, tol):
    """keys[a:b] share the same read id, sorted by diagonal.

    Returns (count, median diagonal) of the densest window of width `tol`."""
    best = 0
    bd = 0
    lo = a
    for hi in range(a, b):
        dh = (keys[hi] & 0x7FFFFFFF) - DIAG_OFF
        while (dh - ((keys[lo] & 0x7FFFFFFF) - DIAG_OFF)) > tol:
            lo += 1
        c = hi - lo + 1
        if c > best:
            best = c
            bd = (keys[(lo + hi) // 2] & 0x7FFFFFFF) - DIAG_OFF
    return best, bd


@njit
def find_candidates(codes, offsets, iH, iR, iP, k, w, min_shared, max_cand,
                    tol, min_overlap, hang):
    """Return candidate pairs (A, B, S, D, C).

    S = 0: read B overlaps read A; S = 1: read B overlaps revcomp(A).
    D = start of B in A' coordinates (estimated), C = shared minimizers.
    """
    n = offsets.shape[0] - 1
    cap = n * max_cand * 3
    oA = np.empty(cap, dtype=np.int32)
    oB = np.empty(cap, dtype=np.int32)
    oS = np.empty(cap, dtype=np.int8)
    oD = np.empty(cap, dtype=np.int32)
    oC = np.empty(cap, dtype=np.int32)
    m = 0
    lens = offsets[1:] - offsets[:-1]
    for i in range(n):
        fwd = codes[offsets[i]:offsets[i + 1]]
        Li = fwd.shape[0]
        cB = np.empty(0, dtype=np.int32)
        cS = np.empty(0, dtype=np.int8)
        cD = np.empty(0, dtype=np.int32)
        cC = np.empty(0, dtype=np.int32)
        for strand in range(2):
            q = fwd if strand == 0 else rc_nb(fwd)
            hh, pp = minimizers(q, k, w)
            lo_idx = np.searchsorted(iH, hh, side="left")
            hi_idx = np.searchsorted(iH, hh, side="right")
            tot = 0
            for t in range(hh.shape[0]):
                tot += hi_idx[t] - lo_idx[t]
            keys = np.empty(tot, dtype=np.int64)
            nk = 0
            for t in range(hh.shape[0]):
                for e in range(lo_idx[t], hi_idx[t]):
                    j = iR[e]
                    if j == i:
                        continue
                    d = pp[t] - iP[e]
                    keys[nk] = (np.int64(j) << np.int64(31)) | np.int64(d + DIAG_OFF)
                    nk += 1
            keys = np.sort(keys[:nk])
            tB = np.empty(nk, dtype=np.int32)
            tD = np.empty(nk, dtype=np.int32)
            tC = np.empty(nk, dtype=np.int32)
            nt = 0
            a = 0
            while a < nk:
                j = keys[a] >> 31
                b = a
                while b < nk and (keys[b] >> 31) == j:
                    b += 1
                if b - a >= min_shared:
                    c, d = _best_cluster(keys, a, b, tol)
                    Lj = lens[j]
                    ovl = min(Li, d + Lj) - max(0, d)
                    if c >= min_shared and ovl >= min_overlap - tol:
                        tB[nt] = j
                        tD[nt] = d
                        tC[nt] = c
                        nt += 1
                a = b
            cB = np.concatenate((cB, tB[:nt]))
            cD = np.concatenate((cD, tD[:nt]))
            cC = np.concatenate((cC, tC[:nt]))
            cS = np.concatenate((cS, np.full(nt, strand, dtype=np.int8)))
        nc = cB.shape[0]
        if nc == 0:
            continue
        # Stratified selection.  Contained reads share the most minimizers with the
        # query, so a plain "top by count" would fill all slots with them and miss
        # the reads that actually extend the query.  Each class (extends to the
        # right / extends to the left / containment) gets its own quota of
        # `max_cand` slots, the best (most shared minimizers) first.
        cat = np.empty(nc, dtype=np.int8)
        for u in range(nc):
            d = cD[u]
            left = -d
            right = d + lens[cB[u]] - Li
            if right > hang and left <= hang:
                cat[u] = 0
            elif left > hang and right <= hang:
                cat[u] = 1
            else:
                cat[u] = 2
        order = np.argsort(-cC, kind="mergesort")
        chosen = np.zeros(nc, dtype=np.bool_)
        used = np.zeros(3, dtype=np.int64)
        for t in range(nc):
            u = order[t]
            if used[cat[u]] < max_cand:
                used[cat[u]] += 1
                chosen[u] = True
        for u in range(nc):
            if not chosen[u]:
                continue
            oA[m] = i
            oB[m] = cB[u]
            oS[m] = cS[u]
            oD[m] = cD[u]
            oC[m] = cC[u]
            m += 1
    return oA[:m], oB[:m], oS[:m], oD[:m], oC[:m]


def candidate_pairs(reads, index, min_shared=3, max_cand=24, tol=None, min_overlap=40,
                    err=0.08, hang=6):
    """Generate de-duplicated candidate pairs, normalised so that A < B."""
    if tol is None:
        tol = int(8 + err * np.median(reads.lengths()))
    A, B, S, D, C = find_candidates(reads.codes, reads.offsets, index.H, index.R, index.P,
                                    index.k, index.w, min_shared, max_cand, tol, min_overlap, hang)
    A = A.astype(np.int64)
    B = B.astype(np.int64)
    D = D.astype(np.int64)
    lens = reads.lengths()
    swap = A > B
    # (a, b, S=0, d) == (b, a, 0, -d);  (a, b, S=1, d) == (b, a, 1, d + Lb - La)
    D_sw = np.where(S == 0, -D, D + lens[B] - lens[A])
    D = np.where(swap, D_sw, D)
    A2 = np.where(swap, B, A)
    B2 = np.where(swap, A, B)
    key = (A2 * len(reads) + B2) * 2 + S
    _, first = np.unique(key, return_index=True)
    first.sort()
    return (A2[first].astype(np.int32), B2[first].astype(np.int32), S[first],
            D[first].astype(np.int32), C[first], int(len(A)))


@njit
def _align_candidates(codes, offsets, A, B, S, D, banded, bw_min, err):
    """Align every candidate pair.

    banded = False: Faza 3, full O(L^2) overlap DP.
    banded = True : Faza 4, only a band of half-width bw = bw_min + err * L around
                    the diagonal D estimated by the minimizer votes.
    Returns rows (si, ei, sj, ej, edits, score) and the number of DP cells."""
    P = A.shape[0]
    out = np.empty((P, 6), dtype=np.int32)
    cells = np.int64(0)
    for p in range(P):
        xa = codes[offsets[A[p]]:offsets[A[p] + 1]]
        x = rc_nb(xa) if S[p] == 1 else xa
        y = codes[offsets[B[p]]:offsets[B[p] + 1]]
        if banded:
            bw = bw_min + int(err * min(x.shape[0], y.shape[0]))
            score, ed, si, ei, sj, ej, c = overlap_banded(x, y, D[p], bw)
            cells += c
        else:
            score, ed, si, ei, sj, ej = overlap_dp(x, y)
            cells += x.shape[0] * y.shape[0]
        out[p, 0] = si
        out[p, 1] = ei
        out[p, 2] = sj
        out[p, 3] = ej
        out[p, 4] = ed
        out[p, 5] = score
    return out, cells


def estimate_max_error(reads, A, B, S, D, min_overlap=40, bw_min=8, n_sample=5000,
                       factor=3.5, lo=0.08, hi=0.2, seed=0):
    """Pilot step: align a random sample of candidate pairs with a loose
    threshold (25 %), take the median divergence d of the true overlaps found
    and return max_error = clip(factor * d, lo, hi).  Two reads with error
    rate e differ by ~2e, and the threshold must also accept the tail of
    that distribution - hence the factor."""
    if len(A) == 0:
        return lo, None
    idx = np.random.default_rng(seed).choice(len(A), min(n_sample, len(A)), replace=False)
    a, b, s, d = A[idx], B[idx], S[idx], D[idx]
    R, _ = _align_candidates(reads.codes, reads.offsets, a, b, s, d, True, bw_min, 0.25)
    ovl = classify(reads.lengths(), a, b, s, R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4],
                   min_overlap, 0.25)
    if len(ovl) < 50:
        return lo, None
    div = float(1 - np.median(ovl.identity))
    return float(np.clip(round(factor * div, 3), lo, hi)), div


def indexed_overlaps(reads, k=15, w=5, min_shared=3, max_cand=24, min_overlap=40,
                     max_error=0.08, timer=None, banded=True, bw_min=8):
    """Index -> candidates -> (banded) DP on candidates.  Returns (Overlaps, info)."""
    from contextlib import nullcontext
    stage = timer.stage if timer else (lambda name: nullcontext())
    with stage("minimizer index"):
        index = MinimizerIndex(reads, k, w)
    if max_cand is None or max_cand == "auto":
        # Faza 10: a read has ~coverage true neighbours; the quota must grow
        # with the coverage (estimated from the minimizer multiplicity), but
        # extra candidates at normal coverage only add false repeat edges.
        # (coverage ~ 3 x median multiplicity; the quota grows only above ~40x)
        cov = 3 * index.median_occ
        max_cand = 24 if cov < 40 else int(round(2.4 * index.median_occ))
    auto = max_error is None or max_error == "auto"
    with stage("candidate generation"):
        A, B, S, D, C, raw = candidate_pairs(reads, index, min_shared, max_cand,
                                             None, min_overlap, 0.08 if auto else max_error)
    est = None
    if auto:                            # Faza 10: adapt the error threshold to the data
        with stage("error-rate estimate"):
            max_error, est = estimate_max_error(reads, A, B, S, D, min_overlap, bw_min)
        if max_error > 0.08:            # wider diagonal tolerance for noisier reads
            with stage("candidate generation"):
                A, B, S, D, C, raw = candidate_pairs(reads, index, min_shared, max_cand,
                                                     None, min_overlap, max_error)
    with stage("overlap alignment"):
        R, cells = _align_candidates(reads.codes, reads.offsets, A, B, S, D, banded,
                                     bw_min, max_error)
        ovl = classify(reads.lengths(), A, B, S, R[:, 0], R[:, 1], R[:, 2], R[:, 3],
                       R[:, 4], min_overlap, max_error)
    info = {"minimizers": index.n_total, "distinct_minimizers": index.n_distinct,
            "masked_minimizers": index.n_masked, "max_occ": index.max_occ,
            "index_MB": round(index.nbytes() / 2 ** 20, 2),
            "candidates": int(len(A)), "dp_cells": int(cells), "max_error": max_error,
            "max_candidates": max_cand, "median_minimizer_occurrence": index.median_occ,
            "estimated_divergence": est,
            "candidate_keys": (A, B, S)}
    return ovl, info
