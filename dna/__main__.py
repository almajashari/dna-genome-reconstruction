"""Command-line interface; a new sub-command is added in each phase.

    python -m dna simulate -o data --genome-length 20000 --coverage 30
    python -m dna stats --reads data/reads.fastq
    python -m dna assemble --method naive   --reads data/reads.fastq -o out   (Faza 2)
    python -m dna assemble --method indexed --reads data/reads.fastq -o out   (Faza 3/4)
"""
import argparse

import numpy as np


def cmd_simulate(a):
    from .simulate import simulate
    info = simulate(a.out, genome_length=a.genome_length, coverage=a.coverage,
                    n_reads=a.n_reads, read_length=a.read_length, sub_rate=a.sub_rate,
                    ins_rate=a.ins_rate, del_rate=a.del_rate, snp_rate=a.snp_rate,
                    indel_rate=a.indel_rate, repeat_count=a.repeat_count,
                    repeat_len=a.repeat_len, dup_frac=a.dup_frac, seed=a.seed)
    for k, v in info.items():
        print(f"{k:>15}: {v:,.2f}" if isinstance(v, float) else f"{k:>15}: {v:,}")


def cmd_stats(a):
    from .seqio import read_reads
    r = read_reads(a.reads)
    L = r.lengths()
    q = r.quals.astype(float)
    print(f"reads           : {len(r):,}")
    print(f"total bases     : {L.sum():,}")
    print(f"length min/avg/max: {L.min()} / {L.mean():.1f} / {L.max()}")
    print(f"quality scores  : {'yes' if r.has_quality else 'no'}"
          + (f" (mean Q{q.mean():.1f}, {100 * (q < 20).mean():.2f}% bases < Q20)"
             if r.has_quality else ""))
    print(f"GC content      : {100 * np.isin(r.codes, (1, 2)).mean():.2f}%")


def cmd_assemble(a):
    """Faza 2 (naive) / Faza 3 (indexed): overlaps -> greedy merge -> evaluation."""
    import json
    import os
    from .evaluate import summarize, true_overlap_keys, pair_recall
    from .naive import all_pairs_overlaps, greedy_merge
    from .index import indexed_overlaps
    from .seqio import read_reads, read_fasta, write_fasta, decode, encode
    from .stats import StageTimer, peak_memory_mb

    a.max_error = None if a.max_error == "auto" else float(a.max_error)
    a.max_candidates = None if a.max_candidates == "auto" else int(a.max_candidates)
    if a.method == "naive" and a.max_error is None:
        a.max_error = 0.08
    T = StageTimer(verbose=not a.quiet)
    with T.stage("load reads"):
        reads = read_reads(a.reads)
    from .report import read_statistics
    st = {"method": a.method, **read_statistics(reads)}
    if a.method == "naive":
        with T.stage("all-pairs overlap alignment"):
            ovl, comparisons = all_pairs_overlaps(reads, a.min_overlap, a.max_error)
        st["comparisons"] = comparisons
    else:
        ovl, info = indexed_overlaps(reads, a.k, a.w, a.min_shared, a.max_candidates,
                                     a.min_overlap, a.max_error, timer=T,
                                     banded=a.align == "banded", bw_min=a.band)
        A, B, _ = info.pop("candidate_keys")
        a.max_error = info["max_error"]           # the estimated value, if "auto"
        st["comparisons"] = info["candidates"]
        st["index"] = info
    n = len(reads)
    st["naive_comparisons"] = n * (n - 1)
    st["overlaps"] = len(ovl)
    st["average_overlap_identity"] = float(ovl.identity.mean()) if len(ovl) else 0.0
    if a.recall:      # simulated data only: compare with the true overlapping pairs
        truth = true_overlap_keys(reads, a.min_overlap + 10)
        st["true_overlapping_pairs"] = int(len(truth))
        if a.method != "naive":
            st["candidate_recall"] = pair_recall(truth, A, B, n)
        st["overlap_recall"] = pair_recall(truth, ovl.a, ovl.b, n)
    if a.no_graph:                      # Faza 2-4: greedy merge directly on the overlaps
        with T.stage("greedy merge"):
            contigs, info = greedy_merge(reads, ovl)
        st.update(info)
    else:                               # Faza 5: simplified overlap graph
        from .graph import OverlapGraph
        with T.stage("overlap graph"):
            G = OverlapGraph(reads, ovl, max_degree=a.max_degree,
                             transitive=not a.no_transitive, tips=not a.no_tips)
        st["graph"] = dict(G.stats)
        if a.recall:
            from .evaluate import true_edges
            _, ok = true_edges(G)
            st["graph"]["false_edges"] = int((~ok).sum() // 2)
        with T.stage("layout (greedy)"):
            contigs, paths = G.contigs(a.min_contig_reads, a.dominance)
        st["graph"]["ambiguous_edges_skipped"] = G.stats["ambiguous_edges_skipped"]
        st["reads_in_layout"] = int(sum(len(p) for p in paths))
        if a.gfa:
            os.makedirs(a.out, exist_ok=True)
            G.write_gfa(os.path.join(a.out, "graph.gfa"), paths)
    from .evaluate import n50
    if a.polish > 0 and contigs:        # Faza 7: consensus error correction
        from .consensus import polish
        from .evaluate import contig_accuracy
        cb = None
        if a.truth_genome and a.polish_trace:
            g = read_fasta(a.truth_genome)[0][1]

            def cb(cs):
                acc = contig_accuracy(cs, g)
                return {"contig_identity": 1 - sum(x["edits"] for x in acc) /
                        max(sum(len(c) for c in cs), 1)}
            st["draft_identity"] = cb(contigs)["contig_identity"]
        with T.stage("consensus polishing"):
            contigs, st["polish"] = polish(reads, contigs, a.polish, a.k, a.w, a.max_error,
                                           use_quality=not a.no_quality, callback=cb)
        st["reads_mapped_to_contigs"] = st["polish"][-1]["mapped_fraction"]
    if a.reference and contigs:         # Faza 8: mutations = polished contigs vs reference
        from .consensus import Pileup, ambiguous_sites
        from .variants import call_variants, write_vcf, load_truth, compare_truth, \
            covered_by_contigs
        os.makedirs(a.out, exist_ok=True)
        with T.stage("variant calling"):
            ref_codes = encode(read_fasta(a.reference)[0][1])
            pile = Pileup(reads, contigs, a.k, a.w, a.max_error)
            calls, alns = call_variants(contigs, pile, ref_codes, a.variant_k,
                                        a.min_depth, a.min_af)
            amb = ambiguous_sites(pile)
        ref_str = decode(ref_codes)
        write_vcf(os.path.join(a.out, "variants.vcf"), calls, ref_str)
        with open(os.path.join(a.out, "ambiguous_sites.tsv"), "w") as fh:
            fh.write("contig\tpos\tallele1\tallele2\tdepth\tsecond_fraction\n")
            for r in amb:
                fh.write("\t".join(map(str, r[:5])) + f"\t{r[5]:.2f}\n")
        al = [x for x in alns if x]
        v = st["variants"] = {
            "called": len(calls), "pass": sum(c["filter"] == "PASS" for c in calls),
            "by_type": {t: sum(c["type"] == t and c["filter"] == "PASS" for c in calls)
                        for t in ("SNP", "INS", "DEL")},
            "contigs_aligned": len(al),
            "reference_covered": len(np.unique(np.concatenate(
                [np.arange(x["ref_start"], x["ref_end"]) for x in al]))) / len(ref_codes)
            if al else 0.0,
            "ambiguous_sites": len(amb)}
        if a.truth_mutations:
            truth = load_truth(a.truth_mutations, ref_str)
            cmp = compare_truth(calls, truth)
            v["truth"] = {k: x for k, x in cmp.items() if k != "fp_calls"}
            v["truth"]["detectable"] = int(covered_by_contigs(truth, alns).sum())
            v["truth"]["recall_detectable"] = cmp["true_positives"] / max(v["truth"]["detectable"], 1)
            v["truth"]["all_calls"] = {k: x for k, x in compare_truth(calls, truth, only_pass=False).items()
                                      if k in ("precision", "recall", "f1")}
            v["false_positive_calls"] = cmp["fp_calls"][:50]
    st["contigs"] = len(contigs)
    st["n50"] = n50([len(c) for c in contigs])
    st["longest_contig"] = max((len(c) for c in contigs), default=0)
    if a.truth_genome:
        from .report import genome_alignment_stats
        with T.stage("evaluation"):
            genome = read_fasta(a.truth_genome)[0][1]
            # Faza 9: identity from the seed-chain-extend alignment (any genome
            # size); the exact Myers search only with --exact-identity
            st.update(summarize(contigs, genome, max_exact=10 ** 12 if a.exact_identity else 0))
            st["evaluation"] = genome_alignment_stats(contigs, encode(genome))
            if st["contig_identity"] is None:
                st["contig_identity"] = st["evaluation"]["identity"]
    st["time_seconds"] = {k: round(v, 3) for k, v in T.times.items()}
    st["time_seconds"]["total"] = round(T.total(), 3)
    st["peak_memory_MB"] = round(peak_memory_mb(), 1)
    os.makedirs(a.out, exist_ok=True)
    write_fasta(os.path.join(a.out, "contigs.fasta"),
                [(f"contig_{i + 1} len={len(c)}", decode(c)) for i, c in enumerate(contigs)])
    with open(os.path.join(a.out, "stats.json"), "w") as fh:
        json.dump(st, fh, indent=2, default=float)
    from .report import markdown_report
    with open(os.path.join(a.out, "report.md"), "w") as fh:
        fh.write(markdown_report(st))
    if not a.quiet:
        for k, v in st.items():
            print(f"{k:>26}: {v}")


def cmd_naive_bench(a):
    import json
    import os
    import subprocess
    import sys
    import numpy as np
    from .simulate import simulate

    rows = []
    sizes = [int(x) for x in a.sizes.split(",")]
    for n in [sizes[0]] + sizes:          # the first run only warms up the JIT cache
        d = os.path.join(a.out, f"n{n}")
        simulate(os.path.join(d, "data"), genome_length=int(n * 150 / a.coverage),
                 n_reads=n, seed=7)
        subprocess.run([sys.executable, "-m", "dna", "assemble", "--method", "naive", "--quiet",
                        "--reads", os.path.join(d, "data", "reads.fastq"),
                        "--truth-genome", os.path.join(d, "data", "sample.fasta"),
                        "-o", os.path.join(d, "out")], check=True)
        with open(os.path.join(d, "out", "stats.json")) as fh:
            rows.append(json.load(fh))
    rows = rows[1:]
    n = np.array([r["reads"] for r in rows], float)
    t = np.array([r["time_seconds"]["all-pairs overlap alignment"] for r in rows])
    c = float((t * n ** 2).sum() / (n ** 4).sum())        # least squares fit t = c n^2
    lines = ["| reads | comparisons | overlap time (s) | fit c·n² (s) | total (s) | memory (MB) "
             "| contigs | N50 | contig identity |", "|" + "---|" * 9]
    for r, ni, ti in zip(rows, n, t):
        lines.append(f"| {r['reads']:,} | {r['comparisons']:,} | {ti:.2f} | {c * ni ** 2:.2f} | "
                     f"{r['time_seconds']['total']:.2f} | {r['peak_memory_MB']:.0f} | "
                     f"{r['contigs']} | {r['n50']:,} | {100 * r['contig_identity']:.2f}% |")
    lines.append("")
    for big in (10_000, 100_000):
        sec = c * big ** 2
        lines.append(f"Extrapolated all-pairs time for {big:,} reads: {sec:,.0f} s "
                     f"(~{sec / 3600:,.1f} hours)")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "results.md"), "w") as fh:
        fh.write(text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dna")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="generate a synthetic dataset")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--genome-length", type=int, default=20_000)
    s.add_argument("--coverage", type=float, default=30.0)
    s.add_argument("--n-reads", type=int, default=None)
    s.add_argument("--read-length", type=int, default=150)
    s.add_argument("--sub-rate", type=float, default=0.008)
    s.add_argument("--ins-rate", type=float, default=0.002)
    s.add_argument("--del-rate", type=float, default=0.002)
    s.add_argument("--snp-rate", type=float, default=0.001)
    s.add_argument("--indel-rate", type=float, default=0.0003)
    s.add_argument("--repeat-count", type=int, default=4)
    s.add_argument("--repeat-len", type=int, default=300)
    s.add_argument("--dup-frac", type=float, default=0.02)
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(func=cmd_simulate)

    t = sub.add_parser("stats", help="summary statistics of a read file")
    t.add_argument("--reads", required=True)
    t.set_defaults(func=cmd_stats)

    nv = sub.add_parser("assemble", help="overlaps + greedy merge (Faza 2/3)")
    nv.add_argument("--method", choices=["naive", "indexed"], default="indexed")
    nv.add_argument("--reads", required=True)
    nv.add_argument("-o", "--out", required=True)
    nv.add_argument("--truth-genome")
    nv.add_argument("--recall", action="store_true",
                    help="simulated data: measure recall of the true overlapping pairs")
    nv.add_argument("--min-overlap", type=int, default=40)
    nv.add_argument("--max-error", default="auto",
                    help="max overlap divergence, or 'auto' (Faza 10: estimated from the data)")
    nv.add_argument("--k", type=int, default=15)
    nv.add_argument("--w", type=int, default=5)
    nv.add_argument("--min-shared", type=int, default=3)
    nv.add_argument("--max-candidates", default="auto",
                    help="candidates per read and class, or 'auto' (Faza 10: from the coverage)")
    nv.add_argument("--align", choices=["banded", "full"], default="banded",
                    help="Faza 4: banded DP (default) or full DP on the candidates")
    nv.add_argument("--band", type=int, default=8, help="minimum band half-width")
    nv.add_argument("--no-graph", action="store_true",
                    help="Faza 2-4 behaviour: greedy merge without the overlap graph")
    nv.add_argument("--no-transitive", action="store_true", help="skip transitive reduction")
    nv.add_argument("--no-tips", action="store_true", help="skip tip removal")
    nv.add_argument("--max-degree", type=int, default=8, help="0 = no degree cap")
    nv.add_argument("--gfa", action="store_true", help="write graph.gfa")
    nv.add_argument("--dominance", type=float, default=0.3,
                    help="Faza 6: margin the chosen edge needs at a branch (0 = plain greedy)")
    nv.add_argument("--min-contig-reads", type=int, default=1)
    nv.add_argument("--polish", type=int, default=2,
                    help="Faza 7: consensus rounds (0 = keep the draft contigs)")
    nv.add_argument("--no-quality", action="store_true",
                    help="Faza 7: unweighted votes (ignore phred qualities)")
    nv.add_argument("--exact-identity", action="store_true",
                    help="also run the exact (slow) Myers search for the contig identity")
    nv.add_argument("--reference", help="Faza 8: reference genome -> variants.vcf")
    nv.add_argument("--truth-mutations", help="simulated data: truth_mutations.tsv")
    nv.add_argument("--variant-k", type=int, default=17)
    nv.add_argument("--min-depth", type=int, default=5)
    nv.add_argument("--min-af", type=float, default=0.6)
    nv.add_argument("--polish-trace", action="store_true",
                    help="with --truth-genome: identity of the draft and after every round")
    nv.add_argument("--quiet", action="store_true")
    nv.set_defaults(func=cmd_assemble)

    nb = sub.add_parser("naive-bench", help="Faza 2: measure the O(n^2) growth")
    nb.add_argument("-o", "--out", required=True)
    nb.add_argument("--sizes", default="250,500,1000,2000")
    nb.add_argument("--coverage", type=float, default=30.0)
    nb.set_defaults(func=cmd_naive_bench)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
