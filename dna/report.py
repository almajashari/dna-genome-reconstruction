"""Faza 9: evaluation and statistics that scale to large genomes.

`evaluate.summarize` (Faza 2) measures contig identity with a Myers
bit-vector SEARCH of every contig in the whole genome: exact, but
O(contig * genome / 64), so it is skipped for genomes > 150 kb.

Here every contig is aligned to the true genome with the seed-chain-extend
aligner of Faza 8 (unique k-mer anchors -> LIS chain -> exact DP in the gaps),
which is ~linear in the contig length.  From the alignments we get

* edit distance and identity of the assembly (for any genome size),
* genome fraction covered by contigs and the duplication ratio,
* unaligned (soft-clipped) bases - e.g. the foreign half of a chimera.

`read_statistics` and `markdown_report` collect the statistics the task
asks for: reads used, overlaps, average overlap quality, contig lengths,
time per stage and peak memory.
"""
import numpy as np

from .variants import RefIndex, anchor_align


def genome_alignment_stats(contigs, genome_codes, k=17):
    idx = RefIndex(genome_codes, k)
    G = len(genome_codes)
    cover = np.zeros(G + 1, dtype=np.int32)          # difference array of covered spans
    edits = aligned = unaligned = spans = 0
    n_unplaced = 0
    for c in contigs:
        a = anchor_align(c, idx)
        if a is None:
            n_unplaced += 1
            unaligned += len(c)
            continue
        edits += a["cost"]
        aligned += a["query_len"] - a["unaligned"]
        unaligned += a["unaligned"]
        cover[a["ref_start"]] += 1
        cover[a["ref_end"]] -= 1
        spans += a["ref_end"] - a["ref_start"]
    depth = np.cumsum(cover[:-1])
    covered = int((depth > 0).sum())
    return {"edit_distance": int(edits), "aligned_bases": int(aligned),
            "unaligned_bases": int(unaligned), "unplaced_contigs": n_unplaced,
            "identity": 1 - edits / aligned if aligned else 0.0,
            "genome_fraction": covered / G if G else 0.0,
            "duplication_ratio": spans / covered if covered else 0.0}


def read_statistics(reads):
    lens = reads.lengths()
    return {"reads": len(reads), "bases": int(lens.sum()),
            "mean_read_length": float(lens.mean()) if len(lens) else 0.0,
            "mean_phred_quality": float(reads.quals.mean()) if len(reads.quals) else 0.0,
            "gc_content": float(np.isin(reads.codes, (1, 2)).mean()) if len(reads.codes) else 0.0}


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def markdown_report(st):
    """Human-readable summary of one run (written next to stats.json)."""
    L = ["# Raporti i rindërtimit", ""]
    sec = [
        ("Leximet", [("Lexime", "reads"), ("Baza", "bases"), ("Gjatësia mesatare", "mean_read_length"),
                     ("Cilësia mesatare phred", "mean_phred_quality")]),
        ("Mbivendosjet", [("Krahasime (kandidatë)", "comparisons"),
                          ("Krahasime naive n(n-1)", "naive_comparisons"),
                          ("Mbivendosje të gjetura", "overlaps"),
                          ("Identiteti mesatar i mbivendosjeve", "average_overlap_identity")]),
        ("Contig-ët", [("Contig-ë", "contigs"), ("N50", "n50"), ("Contig-u më i gjatë", "longest_contig"),
                       ("Lexime në layout", "reads_in_layout"),
                       ("Lexime të përfshira (hartëzuara te contig-ët)", "reads_mapped_to_contigs")]),
    ]
    for title, rows in sec:
        L += [f"## {title}", "", "| Statistika | Vlera |", "|---|---|"]
        L += [f"| {n} | {_fmt(st[k])} |" for n, k in rows if k in st]
        L.append("")
    ev = st.get("evaluation")
    if ev:
        L += ["## Krahasimi me gjenomin e vërtetë", "", "| Metrika | Vlera |", "|---|---|",
              f"| Distanca e editimit (gjithsej) | {ev['edit_distance']:,} |",
              f"| Identiteti | {100 * ev['identity']:.3f}% |",
              f"| Pjesa e gjenomit e mbuluar | {100 * ev['genome_fraction']:.2f}% |",
              f"| Raporti i dyfishimit | {ev['duplication_ratio']:.3f} |",
              f"| Baza të parreshtuara | {ev['unaligned_bases']:,} |"]
        for n, k in [("Bashkime të gabuara (misjoins)", "misjoins"), ("N50 i korrigjuar", "n50_corrected")]:
            if k in st:
                L.append(f"| {n} | {_fmt(st[k])} |")
        L.append("")
    v = st.get("variants")
    if v:
        L += ["## Mutacionet", "", "| Metrika | Vlera |", "|---|---|",
              f"| Thirrje PASS (SNP / INS / DEL) | {v['pass']} ({v['by_type']['SNP']} / "
              f"{v['by_type']['INS']} / {v['by_type']['DEL']}) |",
              f"| Pozicione me alel dytësor | {v['ambiguous_sites']} |"]
        t = v.get("truth")
        if t:
            L += [f"| Mutacione të vërteta | {t['true_mutations']} |",
                  f"| Mutacione të sakta (TP) | {t['true_positives']} |",
                  f"| Precision / Recall / F1 | {100 * t['precision']:.1f}% / "
                  f"{100 * t['recall']:.1f}% / {100 * t['f1']:.1f}% |"]
        L.append("")
    L += ["## Koha dhe memoria", "", "| Faza | Sekonda |", "|---|---|"]
    L += [f"| {k} | {x:.2f} |" for k, x in st.get("time_seconds", {}).items()]
    L += ["", f"Memoria maksimale: {st.get('peak_memory_MB', 0):.0f} MB", ""]
    return "\n".join(L)
