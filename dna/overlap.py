"""Overlap classification and conversion to directed edges.

An alignment between A' (read a, or its reverse complement when s == 1) and
read b covers A'[si:ei] and b[sj:ej].  Depending on what hangs out of the
overlap it is one of:

    DOVE_AB   A' ------------           suffix of A' = prefix of B
                     ------------ B
    DOVE_BA          ------------ A'    suffix of B = prefix of A'
              B ------------
    B_IN_A    A' ----------------       B lies inside A'
                   -------- B
    A_IN_B    the opposite

Reads whose overhangs are all <= hang_tol bases count as contained: two reads
ending at almost the same place would otherwise be neither, and would create
false branches in the graph.
"""
from dataclasses import dataclass

import numpy as np

DOVE_AB, DOVE_BA, A_IN_B, B_IN_A = 0, 1, 2, 3


@dataclass
class Overlaps:
    a: np.ndarray
    b: np.ndarray
    s: np.ndarray          # 1 if read a is reverse-complemented
    kind: np.ndarray
    si: np.ndarray
    ei: np.ndarray
    sj: np.ndarray
    ej: np.ndarray
    length: np.ndarray
    edits: np.ndarray
    identity: np.ndarray

    def __len__(self):
        return len(self.a)


def classify(lens, a, b, s, si, ei, sj, ej, edits, min_overlap, max_error, hang_tol=6):
    """Filter alignments and label them; returns an Overlaps object."""
    a, b, s = (np.asarray(v, dtype=np.int64) for v in (a, b, s))
    si, ei, sj, ej, edits = (np.asarray(v, dtype=np.int64) for v in (si, ei, sj, ej, edits))
    La, Lb = lens[a], lens[b]
    length = np.maximum(ei - si, ej - sj)
    ident = 1.0 - edits / np.maximum(length, 1)
    ok = (length >= min_overlap) & (ident >= 1.0 - max_error)

    b_in_a = (sj <= hang_tol) & (Lb - ej <= hang_tol)
    a_in_b = (si <= hang_tol) & (La - ei <= hang_tol)
    b_smaller = (Lb < La) | ((Lb == La) & (b > a))   # strict order: never remove both
    kind = np.full(len(a), -1, dtype=np.int8)
    kind[b_in_a & (b_smaller | ~a_in_b)] = B_IN_A
    kind[(kind < 0) & a_in_b] = A_IN_B
    cont = b_in_a | a_in_b
    kind[(kind < 0) & ~cont & (sj == 0) & (ei == La)] = DOVE_AB
    kind[(kind < 0) & ~cont & (si == 0) & (ej == Lb)] = DOVE_BA
    ok &= kind >= 0
    k = np.nonzero(ok)[0]
    return Overlaps(a[k], b[k], s[k], kind[k], si[k], ei[k], sj[k], ej[k],
                    length[k], edits[k], ident[k])


def contained_reads(n, ovl):
    c = np.zeros(n, dtype=bool)
    c[ovl.b[ovl.kind == B_IN_A]] = True
    c[ovl.a[ovl.kind == A_IN_B]] = True
    return c


def dovetail_edges(ovl, lens, contained):
    """Directed edges between oriented nodes (2r = read r, 2r+1 = its reverse
    complement).  Every overlap gives an edge u->v and its complement
    comp(v)->comp(u) (comp(x) = x ^ 1).

    Returns dict of arrays: src, dst, cut (position in v where u ends, so
    v[cut:] extends the sequence), length, identity, comp (index of the
    complementary edge)."""
    m = ((ovl.kind == DOVE_AB) | (ovl.kind == DOVE_BA)) & \
        ~contained[ovl.a] & ~contained[ovl.b]
    a, b, s = ovl.a[m], ovl.b[m], ovl.s[m]
    si, ei, sj, ej = ovl.si[m], ovl.ei[m], ovl.sj[m], ovl.ej[m]
    La, Lb = lens[a], lens[b]
    ab = ovl.kind[m] == DOVE_AB
    nA, nB = 2 * a + s, 2 * b
    src = np.where(ab, nA, nB)
    dst = np.where(ab, nB, nA)
    cut = np.where(ab, ej, ei)
    c_cut = np.where(ab, La - si, Lb - sj)
    E = len(src)
    edges = {
        "src": np.concatenate([src, dst ^ 1]),
        "dst": np.concatenate([dst, src ^ 1]),
        "cut": np.concatenate([cut, c_cut]),
        "length": np.concatenate([ovl.length[m]] * 2),
        "identity": np.concatenate([ovl.identity[m]] * 2),
        "comp": np.concatenate([np.arange(E, 2 * E), np.arange(0, E)]),
    }
    shift = lens[edges["src"] >> 1] - edges["cut"]
    ok = (edges["cut"] > 0) & (shift > 0)
    edges["valid"] = ok & ok[edges["comp"]]
    return edges
