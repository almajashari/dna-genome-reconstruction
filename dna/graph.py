"""Faza 5 - the overlap graph and its simplification.

Model
-----
Every read r gives two oriented nodes: 2r (read as is) and 2r+1 (its reverse
complement).  A dovetail overlap "suffix of u = prefix of v" is the directed
edge u -> v; because DNA is double-stranded the same overlap also gives the
complementary edge comp(v) -> comp(u), where comp(x) = x XOR 1.  Every
operation below keeps the graph symmetric (an edge is removed together with
its complement).

Edge attributes
  cut    - position in v where u ends: v[cut:] is the new sequence v adds
  shift  - how far v starts after u:  len(u) - cut
  weight - overlap length * identity  (overlap quality / confidence)

Simplification (each step can be switched off to measure its effect)
  1. containment removal  - a read inside another read adds no layout
                            information (it is used again for consensus later)
  2. degree cap           - keep the K best edges per node end;  an edge must be
                            among the K best out-edges of u AND in-edges of v
  3. transitive reduction - u->x->w together with u->w (shifts add up): the long
                            edge u->w is implied and removed (Myers 2005)
  4. tip removal          - short dead-end branches created by reads with many
                            errors whose continuation was not found
After these steps an error-free, repeat-free genome becomes a single chain;
the nodes that still branch mark repeats or errors.

Faza 6 - layout: greedy maximum-weight path cover with a repeat-aware rule
(see ambiguous_edges / greedy_layout).
"""
import numpy as np

from .overlap import contained_reads, dovetail_edges


class OverlapGraph:
    def __init__(self, reads, ovl, contained=True, max_degree=8, transitive=True, tips=True,
                 tr_fuzz=10, max_tip=3):
        self.reads = reads
        n = len(reads)
        self.n_nodes = 2 * n
        self.lens = reads.lengths()
        self.contained = contained_reads(n, ovl) if contained else np.zeros(n, dtype=bool)
        E = dovetail_edges(ovl, self.lens, self.contained)
        self.src, self.dst, self.cut = E["src"], E["dst"], E["cut"]
        self.comp, self.identity = E["comp"], E["identity"]
        self.weight = E["length"] * E["identity"]
        self.shift = self.lens[self.src >> 1] - self.cut
        self.alive = E["valid"].copy()
        self.stats = {"reads": n, "contained_reads": int(self.contained.sum()),
                      "nodes": int(2 * (n - self.contained.sum())),
                      "edges_initial": self.n_edges()}
        if max_degree:
            self._cap_degree(max_degree)
            self.stats["edges_after_degree_cap"] = self.n_edges()
        if transitive:
            self.stats["edges_transitive_removed"] = self._transitive_reduction(tr_fuzz)
            self.stats["edges_after_transitive_reduction"] = self.n_edges()
        if tips:
            self.stats["edges_tips_removed"] = self._remove_tips(max_tip)
        self.stats["edges_final"] = self.n_edges()
        out_deg = np.bincount(self.src[self.alive], minlength=self.n_nodes)
        in_deg = np.bincount(self.dst[self.alive], minlength=self.n_nodes)
        self.stats["branching_nodes"] = int(((out_deg >= 2) | (in_deg >= 2)).sum())

    def n_edges(self):
        """Number of overlaps (each counted once, not with its complement)."""
        return int(self.alive.sum() // 2)

    def _kill(self, idx):
        self.alive[idx] = False
        self.alive[self.comp[idx]] = False

    # ------------------------------------------------------------------ #
    def _rank_within(self, group, idx):
        """Rank (0 = heaviest) of each edge in idx inside its group."""
        order = np.lexsort((-self.weight[idx], group[idx]))
        g = group[idx][order]
        start = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
        rank_sorted = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
        rank = np.empty(len(idx), dtype=np.int64)
        rank[order] = rank_sorted
        return rank

    def _cap_degree(self, K):
        idx = np.nonzero(self.alive)[0]
        if len(idx):
            keep = (self._rank_within(self.src, idx) < K) & (self._rank_within(self.dst, idx) < K)
            self._kill(idx[~keep])

    def _transitive_reduction(self, fuzz):
        """For each u: mark u->w if u->x and x->w exist with shift(u,x) + shift(x,w)
        ~ shift(u,w).  Cost O(sum over u of deg(u) * deg(x)) = O(V d^2)."""
        idx = np.nonzero(self.alive)[0]
        order = idx[np.lexsort((self.shift[idx], self.src[idx]))]
        indptr = np.searchsorted(self.src[order], np.arange(self.n_nodes + 1)).tolist()
        dst_l = self.dst[order].tolist()
        sh_l = self.shift[order].tolist()
        eid_l = order.tolist()
        reduced = []
        for u in range(self.n_nodes):
            lo, hi = indptr[u], indptr[u + 1]
            if hi - lo < 2:
                continue
            nb = {dst_l[t]: (sh_l[t], eid_l[t]) for t in range(lo, hi)}
            for t in range(lo, hi):
                x, s1 = dst_l[t], sh_l[t]
                for q in range(indptr[x], indptr[x + 1]):
                    r = nb.get(dst_l[q])
                    if r is None or s1 >= r[0]:
                        continue
                    if abs(s1 + sh_l[q] - r[0]) <= fuzz + 0.05 * r[0]:
                        reduced.append(r[1])
        reduced = np.unique(np.array(reduced, dtype=np.int64))
        before = self.n_edges()
        if len(reduced):
            self._kill(reduced)
        return before - self.n_edges()

    def _remove_tips(self, max_tip, rounds=2):
        """Edge u->x is a tip if walking forward from x along unique successors
        reaches a dead end within `max_tip` nodes, while u has another successor
        that is not a tip."""
        before = self.n_edges()
        for _ in range(rounds):
            out = [[] for _ in range(self.n_nodes)]
            for e in np.nonzero(self.alive)[0].tolist():
                out[self.src[e]].append(e)
            dst_l = self.dst.tolist()

            def is_tip(x):
                for _ in range(max_tip):
                    if not out[x]:
                        return True
                    if len(out[x]) > 1:
                        return False
                    x = dst_l[out[x][0]]
                return False

            removed = []
            for u in range(self.n_nodes):
                if len(out[u]) < 2:
                    continue
                tips = [e for e in out[u] if is_tip(dst_l[e])]
                if tips and len(tips) < len(out[u]):
                    removed.extend(tips)
            if not removed:
                break
            self._kill(np.array(removed, dtype=np.int64))
        return before - self.n_edges()

    # ------------------------------------------------------------------ #
    def ambiguous_edges(self, dominance):
        """Faza 6 - repeat handling.

        After simplification a node that still has >= 2 successors (or
        predecessors) normally sits at the border of a repeat: several
        continuations are consistent with the reads.  An edge leaving (entering)
        such a branch is trusted only if it is CLEARLY the best one:
            weight(edge) is the maximum, and
            weight(runner-up) <= (1 - dominance) * weight(edge).
        Edges that fail are not used; the contig ends there instead of risking a
        chimeric join.  dominance = 0 reproduces the plain greedy algorithm,
        dominance = 1 breaks at every branch (unitigs)."""
        N = self.n_nodes
        idx = np.nonzero(self.alive)[0]
        w = self.weight
        best_out, second_out = np.zeros(N), np.zeros(N)
        best_in, second_in = np.zeros(N), np.zeros(N)
        for e in idx[np.argsort(-w[idx], kind="stable")].tolist():
            u, v, we = self.src[e], self.dst[e], w[e]
            if best_out[u] == 0:
                best_out[u] = we
            elif second_out[u] == 0:
                second_out[u] = we
            if best_in[v] == 0:
                best_in[v] = we
            elif second_in[v] == 0:
                second_in[v] = we
        lim = 1.0 - dominance
        ok = (w >= best_out[self.src]) & (second_out[self.src] <= lim * w) & \
             (w >= best_in[self.dst]) & (second_in[self.dst] <= lim * w)
        if dominance <= 0:
            ok[:] = True
        return self.alive & ~ok

    def greedy_layout(self, dominance=0.0):
        """Greedy maximum-weight path cover on the simplified graph.

        Edges are taken from the heaviest; u->v is accepted if u has no
        successor yet, v no predecessor, it closes no cycle (union-find) and it
        does not join a path with its own reverse complement.  With
        dominance > 0 ambiguous edges at branches are skipped (see
        ambiguous_edges).  O(E log E).  Returns paths of (node, incoming edge)."""
        N = self.n_nodes
        skip = self.ambiguous_edges(dominance)
        self.stats["ambiguous_edges_skipped"] = int(skip.sum() // 2)
        parent = list(range(N))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        succ, pred, succ_e = [-1] * N, [-1] * N, [-1] * N
        idx = np.nonzero(self.alive & ~skip)[0]
        order = idx[np.argsort(-self.weight[idx], kind="stable")]
        src, dst, comp = self.src.tolist(), self.dst.tolist(), self.comp.tolist()
        for e in order.tolist():
            u, v = src[e], dst[e]
            if succ[u] != -1 or pred[v] != -1 or (u >> 1) == (v >> 1):
                continue
            ru, rv = find(u), find(v)
            if ru == rv or ru == find(v ^ 1):
                continue
            succ[u], pred[v], succ_e[u] = v, u, e
            cu, cv = v ^ 1, u ^ 1
            succ[cu], pred[cv], succ_e[cu] = cv, cu, comp[e]
            parent[ru] = rv
            parent[find(cu)] = find(cv)
        visited = self.contained.copy()
        paths = []
        for v in range(N):
            if visited[v >> 1] or pred[v] != -1:
                continue
            path = [(v, -1)]
            visited[v >> 1] = True
            while succ[v] != -1:
                e = succ_e[v]
                v = succ[v]
                path.append((v, e))
                visited[v >> 1] = True
            paths.append(path)
        return paths

    def path_sequence(self, path):
        pieces = []
        for node, e in path:
            seq = self.reads.get_codes(node >> 1, node & 1)
            pieces.append(seq if e < 0 else seq[self.cut[e]:])
        return np.concatenate(pieces)

    def contigs(self, min_reads=1, dominance=0.0):
        paths = [p for p in self.greedy_layout(dominance) if len(p) >= min_reads]
        seqs = [self.path_sequence(p) for p in paths]
        order = np.argsort([-len(s) for s in seqs], kind="stable")
        return [seqs[i] for i in order], [paths[i] for i in order]

    def write_gfa(self, path, contig_paths=()):
        """Graph in GFA 1.0 (viewable e.g. with Bandage)."""
        names = self.reads.names
        with open(path, "w") as fh:
            fh.write("H\tVN:Z:1.0\n")
            for r in np.nonzero(~self.contained)[0]:
                fh.write(f"S\t{names[r]}\t*\tLN:i:{self.lens[r]}\n")
            for e in np.nonzero(self.alive)[0]:
                if e > self.comp[e]:
                    continue
                u, v = self.src[e], self.dst[e]
                fh.write(f"L\t{names[u >> 1]}\t{'-' if u & 1 else '+'}\t{names[v >> 1]}\t"
                         f"{'-' if v & 1 else '+'}\t{self.cut[e]}M\n")
            for i, p in enumerate(contig_paths):
                segs = ",".join(f"{names[n >> 1]}{'-' if n & 1 else '+'}" for n, _ in p)
                fh.write(f"P\tcontig_{i + 1}\t{segs}\t*\n")
