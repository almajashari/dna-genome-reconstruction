"""Faza 2 - the naive baseline.

1. ALL-PAIRS OVERLAPS: every read is aligned with every other read, in both
   relative orientations, with the full O(L^2) overlap DP.
       comparisons = n (n - 1)            (n(n-1)/2 pairs x 2 orientations)
       time        = O(n^2 * L^2)
   This is exactly the cost the project asks us to avoid; it is kept as the
   reference point that every later phase is compared against.

2. GREEDY MERGE (classic greedy shortest-superstring heuristic):
   contained reads are dropped, then overlaps are taken from the longest to
   the shortest; an overlap u->v is accepted if u has no successor yet, v has
   no predecessor yet and it does not close a cycle (union-find).  Each chain
   of reads is spelled out as a contig.  No graph simplification and no error
   correction: the contigs keep the reads' sequencing errors.
"""
import numpy as np

from .align import overlap_dp, rc_nb
from .jit import njit
from .overlap import classify, contained_reads, dovetail_edges


@njit
def _overlaps_of(i, codes, offsets, min_overlap, max_error):
    """Align read i (both orientations) against every read j > i."""
    n = offsets.shape[0] - 1
    cap = 2 * (n - i)
    out = np.empty((cap, 8), dtype=np.int32)   # j, s, si, ei, sj, ej, edits, score
    m = 0
    fwd = codes[offsets[i]:offsets[i + 1]]
    rev = rc_nb(fwd)
    for j in range(i + 1, n):
        y = codes[offsets[j]:offsets[j + 1]]
        for s in range(2):
            x = fwd if s == 0 else rev
            score, ed, si, ei, sj, ej = overlap_dp(x, y)
            L = max(ei - si, ej - sj)
            if L >= min_overlap and ed <= max_error * L:
                out[m, 0] = j
                out[m, 1] = s
                out[m, 2] = si
                out[m, 3] = ei
                out[m, 4] = sj
                out[m, 5] = ej
                out[m, 6] = ed
                out[m, 7] = score
                m += 1
    return out[:m]


def all_pairs_overlaps(reads, min_overlap=40, max_error=0.08):
    """Returns (Overlaps, number of read comparisons)."""
    n = len(reads)
    rows, a_ids = [], []
    for i in range(n):
        r = _overlaps_of(i, reads.codes, reads.offsets, min_overlap, max_error)
        rows.append(r)
        a_ids.append(np.full(len(r), i, dtype=np.int64))
    R = np.concatenate(rows) if rows else np.zeros((0, 8), np.int32)
    A = np.concatenate(a_ids) if a_ids else np.zeros(0, np.int64)
    ovl = classify(reads.lengths(), A, R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4],
                   R[:, 5], R[:, 6], min_overlap, max_error)
    return ovl, n * (n - 1)


def greedy_merge(reads, ovl):
    """Greedy superstring layout.  Returns (contigs, info)."""
    n = len(reads)
    lens = reads.lengths()
    contained = contained_reads(n, ovl)
    E = dovetail_edges(ovl, lens, contained)
    N = 2 * n
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    succ, pred, succ_e = [-1] * N, [-1] * N, [-1] * N
    idx = np.nonzero(E["valid"])[0]
    order = idx[np.argsort(-E["length"][idx], kind="stable")]
    src, dst, comp = E["src"].tolist(), E["dst"].tolist(), E["comp"].tolist()
    for e in order.tolist():
        u, v = src[e], dst[e]
        if succ[u] != -1 or pred[v] != -1 or (u >> 1) == (v >> 1):
            continue
        ru, rv = find(u), find(v)
        if ru == rv or ru == find(v ^ 1):      # no cycles, no joining a path to its own rc
            continue
        succ[u], pred[v], succ_e[u] = v, u, e
        cu, cv = v ^ 1, u ^ 1                   # the complementary edge
        succ[cu], pred[cv], succ_e[cu] = cv, cu, comp[e]
        parent[ru] = rv
        parent[find(cu)] = find(cv)

    visited = contained.copy()
    contigs, reads_in_contigs = [], 0
    for v in range(N):
        if visited[v >> 1] or pred[v] != -1:
            continue
        pieces = [reads.get_codes(v >> 1, v & 1)]
        visited[v >> 1] = True
        count = 1
        while succ[v] != -1:
            e = succ_e[v]
            v = succ[v]
            pieces.append(reads.get_codes(v >> 1, v & 1)[E["cut"][e]:])
            visited[v >> 1] = True
            count += 1
        contigs.append(np.concatenate(pieces))
        reads_in_contigs += count
    contigs.sort(key=len, reverse=True)
    info = {"contained_reads": int(contained.sum()),
            "dovetail_edges": int(E["valid"].sum() // 2),
            "reads_in_layout": reads_in_contigs}
    return contigs, info
