"""Alignment kernels (Numba accelerated).

Faza 2: overlap_dp - full dynamic-programming *overlap* alignment, O(Lx * Ly).

An overlap alignment between reads x and y finds the best way to place a
suffix of one read over a prefix of the other (or one inside the other).
Gaps at the beginning and at the end are free, so the alignment must start
on the first row or first column and end on the last row or last column.

Scoring (maximised): match +1, mismatch -2, gap -2.  A positive score rewards
long overlaps; the penalties make random (wrong) overlaps score badly.
Along the optimal path we also carry the number of edits and the start cell
("origin"), so the overlap coordinates are known without a traceback matrix:
memory is O(Ly) instead of O(Lx * Ly).
"""
import numpy as np

from .jit import njit

NEG = -(1 << 29)
MATCH, MISMATCH, GAP = 1, -2, -2


@njit
def rc_nb(seq):
    """Reverse complement of an encoded sequence (N stays N)."""
    L = seq.shape[0]
    out = np.empty(L, dtype=np.uint8)
    for i in range(L):
        c = seq[L - 1 - i]
        out[i] = 3 - c if c < 4 else 4
    return out


@njit
def overlap_dp(x, y):
    """Full overlap alignment of x and y.

    Returns (score, edits, si, ei, sj, ej): the overlap covers x[si:ei] and
    y[sj:ej]; either si == 0 or sj == 0, and either ei == len(x) or ej == len(y).
    """
    n = x.shape[0]
    m = y.shape[0]
    ps = np.zeros(m + 1, dtype=np.int32)      # previous row: score
    pe = np.zeros(m + 1, dtype=np.int32)      #               edits
    po = np.zeros(m + 1, dtype=np.int32)      #               origin
    cs = np.zeros(m + 1, dtype=np.int32)
    ce = np.zeros(m + 1, dtype=np.int32)
    co = np.zeros(m + 1, dtype=np.int32)
    for j in range(m + 1):                    # row 0: free start in y
        po[j] = -j
    best = NEG
    bE = 0
    bi = 0
    bj = 0
    bO = 0
    for i in range(1, n + 1):
        cs[0] = 0                             # column 0: free start in x
        ce[0] = 0
        co[0] = i
        xi = x[i - 1]
        for j in range(1, m + 1):
            if xi == y[j - 1] and xi < 4:
                s = ps[j - 1] + MATCH
                e = pe[j - 1]
            else:
                s = ps[j - 1] + MISMATCH
                e = pe[j - 1] + 1
            o = po[j - 1]
            up = ps[j] + GAP
            if up > s:
                s = up
                e = pe[j] + 1
                o = po[j]
            left = cs[j - 1] + GAP
            if left > s:
                s = left
                e = ce[j - 1] + 1
                o = co[j - 1]
            cs[j] = s
            ce[j] = e
            co[j] = o
        if cs[m] > best:                      # end on the last column
            best = cs[m]
            bE = ce[m]
            bi = i
            bj = m
            bO = co[m]
        if i == n:                            # end on the last row
            for j in range(m + 1):
                if cs[j] > best:
                    best = cs[j]
                    bE = ce[j]
                    bi = i
                    bj = j
                    bO = co[j]
        ps, cs = cs, ps
        pe, ce = ce, pe
        po, co = co, po
    si = bO if bO >= 0 else 0
    sj = -bO if bO < 0 else 0
    return best, bE, si, bi, sj, bj


# --------------------------------------------------------------------------- #
# Faza 4: banded overlap alignment
# --------------------------------------------------------------------------- #
@njit
def overlap_banded(x, y, d, bw):
    """Overlap alignment restricted to a band of half-width `bw` around the
    diagonal predicted by the index (y[0] expected at x[d], i.e. j = i - d).

    Only cells with |(j - i) + d| <= bw are computed: O(len(x) * (2 bw + 1))
    instead of O(len(x) * len(y)).  Same scoring and same output as overlap_dp:
    (score, edits, si, ei, sj, ej, cells_computed).

    The band moves exactly one column to the right per row, so only the cell
    left of the band (cur[lo - 1]) has to be reset; the cell right of the band
    in the previous row was never written (it stays NEG from initialisation).
    """
    n = x.shape[0]
    m = y.shape[0]
    ps = np.full(m + 1, NEG, dtype=np.int32)
    pe = np.zeros(m + 1, dtype=np.int32)
    po = np.zeros(m + 1, dtype=np.int32)
    cs = np.full(m + 1, NEG, dtype=np.int32)
    ce = np.zeros(m + 1, dtype=np.int32)
    co = np.zeros(m + 1, dtype=np.int32)
    best = NEG
    bE = 0
    bi = 0
    bj = 0
    bO = 0
    cells = 0
    lo = max(0, -d - bw)
    hi = min(m, -d + bw)
    for j in range(lo, hi + 1):            # row 0 (free start in y)
        ps[j] = 0
        pe[j] = 0
        po[j] = -j
    for i in range(1, n + 1):
        lo = max(0, i - d - bw)
        hi = min(m, i - d + bw)
        if lo > hi:
            if i - d - bw > m:             # band has left the matrix: done
                break
            continue                       # band not yet inside the matrix
        if lo >= 1:
            cs[lo - 1] = NEG
        xi = x[i - 1]
        for j in range(lo, hi + 1):
            cells += 1
            if j == 0:                     # column 0 (free start in x)
                cs[0] = 0
                ce[0] = 0
                co[0] = i
                continue
            if xi == y[j - 1] and xi < 4:
                s = ps[j - 1] + MATCH
                e = pe[j - 1]
            else:
                s = ps[j - 1] + MISMATCH
                e = pe[j - 1] + 1
            o = po[j - 1]
            up = ps[j] + GAP
            if up > s:
                s = up
                e = pe[j] + 1
                o = po[j]
            left = cs[j - 1] + GAP
            if left > s:
                s = left
                e = ce[j - 1] + 1
                o = co[j - 1]
            cs[j] = s
            ce[j] = e
            co[j] = o
        if i == n:
            for j in range(lo, hi + 1):
                if cs[j] > best:
                    best = cs[j]
                    bE = ce[j]
                    bi = i
                    bj = j
                    bO = co[j]
        elif hi == m and cs[m] > best:
            best = cs[m]
            bE = ce[m]
            bi = i
            bj = m
            bO = co[m]
        ps, cs = cs, ps
        pe, ce = ce, pe
        po, co = co, po
    si = bO if bO >= 0 else 0
    sj = -bO if bO < 0 else 0
    return best, bE, si, bi, sj, bj, cells


# --------------------------------------------------------------------------
# Faza 7: semi-global banded alignment WITH traceback (read -> contig).
# --------------------------------------------------------------------------
INF = 1 << 29


@njit
def semiglobal_banded(x, y, c0, bw):
    """Edit-distance alignment of ALL of x inside y (free ends in y).

    Only cells with |j - i - c0| <= bw are computed, so time and the
    traceback matrix are O(len(x) * bw).  Returns (cost, y_start, ops) where
    ops: 0 = match/mismatch, 1 = insertion (base only in x), 2 = deletion
    (base only in y).
    """
    n = x.shape[0]
    m = y.shape[0]
    W = 2 * bw + 1
    tb = np.zeros((n + 1, W), dtype=np.uint8)
    prev = np.full(W, INF, dtype=np.int32)
    cur = np.full(W, INF, dtype=np.int32)
    for t in range(W):
        j = c0 + t - bw
        if 0 <= j <= m:
            prev[t] = 0                      # free start anywhere in y
    for i in range(1, n + 1):
        xi = x[i - 1]
        for t in range(W):
            j = i + c0 + t - bw
            if j < 0 or j > m:
                cur[t] = INF
                continue
            best = INF
            op = 0
            if j >= 1 and prev[t] < INF:
                best = prev[t] + (0 if (xi == y[j - 1] and xi < 4) else 1)
            if t + 1 < W and prev[t + 1] < INF and prev[t + 1] + 1 < best:
                best = prev[t + 1] + 1
                op = 1
            if t >= 1 and j >= 1 and cur[t - 1] < INF and cur[t - 1] + 1 < best:
                best = cur[t - 1] + 1
                op = 2
            cur[t] = best
            tb[i, t] = op
        prev, cur = cur, prev
    bt = -1
    cost = INF
    for t in range(W):                       # free end anywhere in y
        if prev[t] < cost:
            cost = prev[t]
            bt = t
    if bt < 0:
        return INF, 0, np.zeros(0, dtype=np.uint8)
    ops = np.empty(n + m + 1, dtype=np.uint8)
    k = 0
    i = n
    t = bt
    while i > 0:
        op = tb[i, t]
        ops[k] = op
        k += 1
        if op == 0:
            i -= 1
        elif op == 1:
            i -= 1
            t += 1
        else:
            t -= 1
    y_start = c0 + t - bw
    out = np.empty(k, dtype=np.uint8)
    for q in range(k):
        out[q] = ops[k - 1 - q]
    return cost, y_start, out


# --------------------------------------------------------------------------
# Faza 8: exact edit-distance alignment with traceback for SHORT gaps
# (the pieces between two exact k-mer anchors of a contig and the reference).
# --------------------------------------------------------------------------
@njit
def nw_align(x, y, free_y_start, free_y_end):
    """Edit-distance alignment of x vs y with traceback, O(len(x) * len(y)).

    Returns (cost, y_start, y_end, ops) - ops as in semiglobal_banded.
    Among equally good paths an open gap is continued, so an indel of
    several bases is reported as ONE event and not as scattered ones.
    """
    n = x.shape[0]
    m = y.shape[0]
    D = np.empty((n + 1, m + 1), dtype=np.int32)
    tb = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for j in range(m + 1):
        D[0, j] = 0 if free_y_start else j
        tb[0, j] = 2
    for i in range(1, n + 1):
        D[i, 0] = i
        tb[i, 0] = 1
        xi = x[i - 1]
        for j in range(1, m + 1):
            best = D[i - 1, j - 1] + (0 if (xi == y[j - 1] and xi < 4) else 1)
            op = 0
            c = D[i - 1, j] + 1
            if c < best:
                best = c
                op = 1
            c = D[i, j - 1] + 1
            if c < best:
                best = c
                op = 2
            D[i, j] = best
            tb[i, j] = op
    j_end = m
    if free_y_end:
        for j in range(m + 1):
            if D[n, j] < D[n, j_end]:
                j_end = j
    cost = D[n, j_end]
    ops = np.empty(n + m + 1, dtype=np.uint8)
    k = 0
    i = n
    j = j_end
    last = 0
    while i > 0 or (j > 0 and not free_y_start):
        op = tb[i, j]
        if last == 1 and i > 0 and D[i - 1, j] + 1 == D[i, j]:
            op = 1
        elif last == 2 and j > 0 and D[i, j - 1] + 1 == D[i, j]:
            op = 2
        last = op
        ops[k] = op
        k += 1
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            i -= 1
        else:
            j -= 1
    out = np.empty(k, dtype=np.uint8)
    for q in range(k):
        out[q] = ops[k - 1 - q]
    return cost, j, j_end, out
