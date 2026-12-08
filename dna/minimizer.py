"""(w,k)-minimizer sampling of k-mers.

Instead of indexing every k-mer, only the k-mer with the smallest hash in each
window of `w` consecutive k-mers is kept.  Two sequences that share an exact
substring of length >= w+k-1 are guaranteed to share a minimizer, while the
index shrinks by a factor of about (w+1)/2.  The hash is an invertible integer
mix (as used by minimap2) so that poly-A style k-mers are not always chosen.
"""
import numpy as np

from .jit import njit

INVALID = np.int64(9223372036854775807)


@njit
def hash64(key, mask):
    key = (~key + (key << 21)) & mask
    key = key ^ (key >> 24)
    key = (key + (key << 3) + (key << 8)) & mask
    key = key ^ (key >> 14)
    key = (key + (key << 2) + (key << 4)) & mask
    key = key ^ (key >> 28)
    key = (key + (key << 31)) & mask
    return key


@njit
def kmer_hashes(seq, k):
    """Hash of every k-mer of `seq` (INVALID if the k-mer contains N)."""
    L = seq.shape[0]
    n = L - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    mask = (np.int64(1) << np.int64(2 * k)) - np.int64(1)
    val = np.int64(0)
    last_n = -1
    for i in range(L):
        c = seq[i]
        if c > 3:
            last_n = i
            c = 0
        val = ((val << np.int64(2)) | np.int64(c)) & mask
        if i >= k - 1:
            if last_n > i - k:
                out[i - k + 1] = INVALID
            else:
                out[i - k + 1] = hash64(val, mask)
    return out


@njit
def minimizers(seq, k, w):
    """Return (hashes, positions) of the (w,k)-minimizers of `seq`."""
    h = kmer_hashes(seq, k)
    n = h.shape[0]
    out_h = np.empty(max(n, 1), dtype=np.int64)
    out_p = np.empty(max(n, 1), dtype=np.int32)
    m = 0
    if n == 0:
        return out_h[:0], out_p[:0]
    ww = w if w <= n else n
    last = -1
    for s in range(n - ww + 1):
        best = INVALID
        bp = -1
        for t in range(s, s + ww):
            if h[t] < best:
                best = h[t]
                bp = t
        if bp >= 0 and bp != last:
            out_h[m] = best
            out_p[m] = bp
            m += 1
            last = bp
    return out_h[:m], out_p[:m]


@njit
def all_minimizers(codes, offsets, k, w):
    """Minimizers of every read in a packed read set (forward strand)."""
    n = offsets.shape[0] - 1
    total = 0
    for i in range(n):
        L = offsets[i + 1] - offsets[i]
        if L >= k:
            total += L - k + 1
    H = np.empty(total, dtype=np.int64)
    R = np.empty(total, dtype=np.int32)
    P = np.empty(total, dtype=np.int32)
    m = 0
    for i in range(n):
        hh, pp = minimizers(codes[offsets[i]:offsets[i + 1]], k, w)
        for t in range(hh.shape[0]):
            H[m] = hh[t]
            R[m] = i
            P[m] = pp[t]
            m += 1
    return H[:m], R[:m], P[:m]
