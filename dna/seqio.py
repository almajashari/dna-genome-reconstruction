"""Sequence input/output and 2-bit style encoding.

Bases are stored as uint8 codes: A=0, C=1, G=2, T=3, N(other)=4.
All reads are packed into one contiguous array (`codes`) with an `offsets`
array, which is far more memory-efficient than a list of Python strings and
lets the Numba kernels work on them directly.
"""
import gzip
import numpy as np

DEFAULT_QUAL = 30

_ENC = np.full(256, 4, dtype=np.uint8)
for _c, _v in zip("ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)):
    _ENC[ord(_c)] = _v
_DEC = np.frombuffer(b"ACGTN", dtype=np.uint8)
_COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def encode(seq: str) -> np.ndarray:
    return _ENC[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def decode(codes: np.ndarray) -> str:
    return _DEC[codes].tobytes().decode("ascii")


def revcomp_codes(codes: np.ndarray) -> np.ndarray:
    return _COMP[codes[::-1]]


def revcomp(seq: str) -> str:
    return decode(revcomp_codes(encode(seq)))


class ReadSet:
    """A packed collection of reads (codes + optional phred qualities)."""

    def __init__(self, names, seqs, quals=None):
        self.names = list(names)
        lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
        self.offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
        np.cumsum(lens, out=self.offsets[1:])
        self.codes = encode("".join(seqs)) if seqs else np.zeros(0, np.uint8)
        self.has_quality = quals is not None
        if quals is not None:
            q = np.frombuffer("".join(quals).encode("ascii"), dtype=np.uint8)
            self.quals = (q.astype(np.int16) - 33).clip(0, 60).astype(np.uint8)
        else:
            self.quals = np.full(len(self.codes), DEFAULT_QUAL, dtype=np.uint8)

    def __len__(self):
        return len(self.offsets) - 1

    def length(self, i):
        return int(self.offsets[i + 1] - self.offsets[i])

    def lengths(self):
        return np.diff(self.offsets)

    def get_codes(self, i, strand=0):
        c = self.codes[self.offsets[i]:self.offsets[i + 1]]
        return c if strand == 0 else revcomp_codes(c)

    def get_seq(self, i, strand=0):
        return decode(self.get_codes(i, strand))

    def subset(self, keep):
        keep = np.asarray(keep, dtype=np.int64)
        out = ReadSet.__new__(ReadSet)
        out.names = [self.names[i] for i in keep]
        lens = self.offsets[keep + 1] - self.offsets[keep]
        out.offsets = np.zeros(len(keep) + 1, dtype=np.int64)
        np.cumsum(lens, out=out.offsets[1:])
        idx = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in keep]) \
            if len(keep) else np.zeros(0, np.int64)
        out.codes = self.codes[idx]
        out.quals = self.quals[idx]
        out.has_quality = self.has_quality
        return out


def _open(path, mode="rt"):
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def read_fasta(path):
    """Return a list of (name, sequence)."""
    records, name, chunks = [], None, []
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks).upper()))
                name, chunks = line[1:].split()[0] if len(line) > 1 else "seq", []
            else:
                chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks).upper()))
    return records


def read_reads(path) -> ReadSet:
    """Read FASTQ (with qualities) or FASTA (without) - detected automatically."""
    with _open(path) as fh:
        first = fh.read(1)
    if first == ">":
        recs = read_fasta(path)
        return ReadSet([r[0] for r in recs], [r[1] for r in recs])
    names, seqs, quals = [], [], []
    with _open(path) as fh:
        while True:
            h = fh.readline()
            if not h:
                break
            if not h.strip():
                continue
            s = fh.readline().strip().upper()
            fh.readline()
            q = fh.readline().strip()
            if len(q) != len(s):
                raise ValueError(f"Quality length mismatch for read {h.strip()}")
            names.append(h[1:].split()[0])
            seqs.append(s)
            quals.append(q)
    return ReadSet(names, seqs, quals)


def write_fasta(path, records, width=80):
    with _open(path, "wt") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")


def write_fastq(path, records):
    """records: iterable of (name, seq, phred_list)."""
    with _open(path, "wt") as fh:
        for name, seq, q in records:
            fh.write(f"@{name}\n{seq}\n+\n{''.join(chr(min(int(x), 60) + 33) for x in q)}\n")
